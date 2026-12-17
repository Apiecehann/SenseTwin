"""Task environment glue: binds a :class:`~tasks.interfaces.Task` to a warp-first environment.

Responsibilities that belong here rather than in a task or in a model:

* **spec ↔ runtime validation** — the declared observation groups, dimensions, action dimension and required
  capabilities are checked against the built environment. A truncated or misordered observation vector still trains
  and still produces plausible curves, which is the worst possible failure for an observation-scaling study, so it is
  checked loudly instead (``OSL-TASK-*`` codes).
* **the metric channel** — upstream's ``ManagerBasedRLEnv`` populates ``extras["log"]`` from the managers on reset;
  the env adds the task's own metrics there so the logger module sees one dictionary.
* **evaluation** — aggregate the per-environment success latch into an :class:`~tasks.interfaces.EvaluationResult`
  without putting Python in the step loop.

:class:`ManipulationTaskEnv` is assembled from the mixins beside this file, one subject each, and every one of them is
re-exported here so that ``from tasks.env import X`` and ``tasks.env.X`` are unchanged. :mod:`tasks.env_scene` builds
the scene, :mod:`tasks.env_channels` the surfaces a controller and the MDP read, :mod:`tasks.env_state` the device
arrays they are addressed by, :mod:`tasks.env_reset` the park/settle/reset/step loop, :mod:`tasks.env_appearance` the
draws, and :mod:`tasks.env_record` the per-episode record. What is left here is what the three responsibilities above
are: :class:`TaskEnv`, its spec validation, and the two workflow classes.
"""

from __future__ import annotations

from typing import Any, ClassVar, Mapping, Sequence

import torch
import warp as wp

from sensetwin.sim.backends import ManagerBasedRLEnvWarp
from sensetwin.sim.backends.newton_contact import CONTACT_KE, CONTACT_KD, bind_contact_dimensions, bind_contact_stiffness, bind_hydroelastic, contact_dimensions, hydroelastic_shape_indices
from sensetwin.sim.backends.newton_sky import SKY_LABEL, bind_sky, sky_shape_indices
from sensetwin.sensors.tactile.backends.newton_pad import bind_pads, pads, place_pads
from sensetwin.robots.franka import FRANKA_EE_BODY
from sensetwin.robots.hold import settle_pose
from sensetwin.sensors.vision.appearance import ShapeRow, map_rows, shape_rows, tracer_appearance, write_light_rig, write_paint, write_sky, write_texture
from sensetwin.sensors.vision.camera import camera_entity_name, camera_mounts, install_level, install_stated_lens
from sensetwin.sensors.vision.renderers import APPEARANCE_STAGE, APPEARANCE_TRACER
from sensetwin.sensors.vision.stage_appearance import stage_appearance, write_light_rig as write_stage_rig, write_paint as write_stage_paint, write_sky as write_stage_sky, write_texture as write_stage_texture
from sensetwin.sensors.tactile.tactile import pad_press, tactile_entity_name
from sensetwin.envs.appearance import draws_lighting, paint_targets, sample_lighting, sample_paint, sample_texture, texture_targets
from sensetwin.envs.cfg import ARM_JOINTS, CONTACT_SENSOR, CONTROL_HZ, GRIPPER_JOINTS, HAND_CONTACT_SENSOR
from sensetwin.envs.env_appearance import _AppearanceDraw
from sensetwin.envs.env_channels import _Channels
from sensetwin.envs.env_record import _EpisodeRecord
from sensetwin.envs.env_reset import _ResetChain
from sensetwin.envs.scenes.construction import _SceneBuild
from sensetwin.envs.env_state import EE_BODY_EXPR, _DeviceState

from sensetwin.envs.kit import TABLE_BODY, bind_asset_paths, bind_sensors, frame_position, identity_quat_xyzw
import sensetwin.envs.mdp.state as st
from sensetwin.envs.interfaces import EvaluationResult, Task

__all__ = ["PARK_WORKSPACE_MARGIN", "ManipulationTaskEnv", "ManagerTaskEnv", "TaskEnv", "TaskSpecError"]

PARK_WORKSPACE_MARGIN: float = 0.10
"""How far inside the drop check's workspace bound every park pose has to sit [m].

A park is where the objects wait while :meth:`ManipulationTaskEnv._settle_robot` measures the plant, and that measurement
is refused when an episode ends while it runs: a termination resets the scene, which puts the objects back under the arm
being measured. ``time_out`` cannot fire (the episode clock is held at zero) and each family chooses its park so the
success predicate cannot latch, so the term a park has to respect is ``object_dropped``: an object past
``workspace_half_extent`` from its environment's origin, or below ``min_height``, ends one.

**A parked object does not stay where it was put.** It is written at the height its family spawns it at, so it lands,
and the landing can throw it: a cup parked 0.02 m inside the bound was measured 0.036 m *outside* it and 0.099 m above
the table, at the instant the episode it ended was reset (read off the poses on entry to ``_reset_idx``, which is where
an object that ended an episode is still standing where it did). The margin is what keeps a throw out of the bound, and
``tests/tasks/test_park.py`` holds every family's park to it.
"""


class TaskSpecError(RuntimeError):
    """Raised when a task's declared spec does not match the built environment.

    Attributes:
        code: Stable ``OSL-TASK-*`` error code.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


class TaskEnv(Task):
    """Shared behaviour for task environments, independent of the workflow."""

    #: Capability strings the running process was verified to provide; set by the boot seam (Module 01) when
    #: available. ``None`` disables ``OSL-TASK-004`` rather than failing open.
    available_capabilities: frozenset[str] | None = None

    def _validate_spec_against_runtime(self) -> None:
        """Checks the declared spec against the built environment.

        Raises:
            TaskSpecError: With ``OSL-TASK-001`` (missing group), ``OSL-TASK-002`` (dimension mismatch),
                ``OSL-TASK-004`` (missing capability), ``OSL-TASK-005`` (action dimension mismatch) or
                ``OSL-TASK-006`` (an image group whose pixels and declared shape disagree).
        """
        spec = self.spec

        for group in spec.observations.groups:
            if group.name not in self.single_observation_space.spaces:
                raise TaskSpecError(
                    "OSL-TASK-001",
                    f"task {spec.task_id!r} declares observation group {group.name!r} but the environment exposes "
                    f"{sorted(self.single_observation_space.spaces)}",
                )
            actual = int(self.single_observation_space[group.name].shape[0])
            if actual != group.flattened_dim:
                raise TaskSpecError(
                    "OSL-TASK-002",
                    f"observation group {group.name!r} declared dim {group.flattened_dim} but the environment built "
                    f"dim {actual}; the policy would train on a different observation than the spec claims",
                )
            if group.is_image:
                # A group that is pictures says so twice — a width in numbers and a pixel grid — and the two are the
                # same statement: `terms` images of `height x width x 3` channels. Checked because a model reshapes the
                # row by the declared grid, so a spec that disagreed with itself would hand a model a picture whose
                # rows and columns are the wrong way round, which is a scrambled image rather than an error.
                if not group.image_shape:
                    raise TaskSpecError(
                        "OSL-TASK-006",
                        f"observation group {group.name!r} carries {group.kind} data and declares no pixel grid, so "
                        f"there is nothing to say how its {group.dim} channels are laid out",
                    )
                height, width = group.image_shape
                channels = int(group.metadata.get("channels", 3))
                expected = len(group.terms) * int(height) * int(width) * channels
                if expected != group.dim:
                    raise TaskSpecError(
                        "OSL-TASK-006",
                        f"observation group {group.name!r} is {group.dim} channel(s) wide and its {len(group.terms)} "
                        f"term(s) at {width}x{height} come to {expected}; the width and the pixel grid are one "
                        f"statement, so the two disagreeing means one of them was written by hand",
                    )

        if spec.action.dim and spec.action.dim != int(self.single_action_space.shape[0]):
            raise TaskSpecError(
                "OSL-TASK-005",
                f"action dim declared {spec.action.dim} but the environment built "
                f"{int(self.single_action_space.shape[0])}",
            )

        if self.available_capabilities is not None:
            missing = sorted(set(spec.required_capabilities()) - set(self.available_capabilities))
            if missing:
                raise TaskSpecError(
                    "OSL-TASK-004",
                    f"task {spec.task_id!r} requires capabilities that are not available: {missing}",
                )

    def task_metrics(self) -> Mapping[str, float]:
        """Returns task metrics for the logger, read from the environment's log channel.

        Returns:
            Metric name to value. Keys are prefixed with ``Task/``.
        """
        log = self.extras.get("log", {}) if hasattr(self, "extras") else {}
        return {f"Task/{key}": float(value) for key, value in log.items() if isinstance(value, (int, float))}

    @staticmethod
    def _host_values(values: Any) -> list[Any] | None:
        """Converts a per-environment buffer to a plain Python list, whatever the backend exposes.

        The warp-first environment is not uniformly warp-typed: task-owned buffers are ``wp.array`` (which has
        ``.numpy()``), while the manager's own ``reset_terminated`` / ``reset_time_outs`` are **torch** tensors on the
        device, and ``.numpy()`` on those raises — on CUDA with a ``TypeError`` about device type, which is how this
        was found. Torch is checked first because every torch tensor also *has* a ``.numpy`` attribute, so the reverse
        order would still pick the failing branch.

        Deliberately returns raw values rather than booleans: this reads both flag buffers *and* the success **step**
        counters, where ``-1`` means "never succeeded" — and ``bool(-1)`` is ``True``, so coercing here would report
        every episode as a success.

        Args:
            values: A ``wp.array``, a torch tensor, a sequence, or ``None``.

        Returns:
            A flat list of the values, or ``None`` when there is no buffer to read.
        """
        if values is None:
            return None
        if hasattr(values, "detach"):  # torch tensor, possibly on the device
            return values.detach().reshape(-1).to("cpu").tolist()
        if hasattr(values, "numpy"):  # warp array
            return values.numpy().reshape(-1).tolist()
        return list(values)

    def evaluate_rollout(self) -> EvaluationResult:
        """Aggregates the per-environment success latch into an evaluation result.

        Reads the device-side counters directly: no per-environment Python loop, and the outcome label is derived from
        the latch plus the termination terms that fired.

        Returns:
            The aggregated result.
        """
        first_steps = self._host_values(self.first_success_step_wp) or ()  # type: ignore[attr-defined]
        per_env = tuple(int(step) >= 0 for step in first_steps)
        steps = tuple(int(step) for step in first_steps)

        terminated = self._host_values(getattr(self, "reset_terminated", None))
        outcomes = []
        for index, success in enumerate(per_env):
            if success:
                outcomes.append("success")
            elif terminated is not None and bool(terminated[index]):
                outcomes.append("dropped")
            else:
                outcomes.append("timeout")

        return EvaluationResult(per_env_success=per_env, first_success_step=steps, outcomes=tuple(outcomes))


class ManagerTaskEnv(TaskEnv, ManagerBasedRLEnvWarp):
    """Default workflow: MDP terms selected and composed in config, executed by the warp-first manager env.

    On construction the declared spec is validated against the built environment; the first mismatch raises rather
    than silently training a controller on a different observation surface.
    """

    def __init__(self, cfg: Any, render_mode: str | None = None, **kwargs: Any):
        """Initialises the environment and validates the task spec.

        Args:
            cfg: Task config (a :class:`~tasks.cfg.ManagerTaskCfg` subclass).
            render_mode: Gymnasium render mode.
            **kwargs: Forwarded to the environment base class.
        """
        from sensetwin.sim.preflight import preflight_launch
        from sensetwin.sim.upstream import register_warp_roots

        sensors = getattr(cfg, "sensors", None)
        automatic_cfg = getattr(sensors, "automatic_contacts", None)
        audio_source_cfg = getattr(sensors, "audio_source", None)
        self._automatic_contact_runtime = None
        self._audio_source_runtime = None
        self._audio_source_adapter = None
        recorder = None
        if automatic_cfg is not None:
            from sensetwin.sim.backends.newton_contact_force import configure
            from sensetwin.sim.backends.newton_contact_snapshot import (
                LatestContactRecorder,
            )

            physics = getattr(cfg.sim, "physics", None)
            if physics is not None:
                cfg.sim.physics = configure(physics)
            # Register before super(): model construction fires PHYSICS_READY.
            recorder = LatestContactRecorder(summary_capacity=getattr(
                automatic_cfg, "summary_capacity", 4096),
                impact_run_capacity=getattr(
                    automatic_cfg, "impact_run_capacity", 4096),
                capture_substeps=getattr(
                    automatic_cfg, "capture_substeps", False),
                substep_force_capacity=getattr(
                    automatic_cfg, "substep_force_capacity", 262144))
            self._automatic_contact_recorder = recorder
        try:
            self.preflight = preflight_launch(
                cfg,
                requires_ppisp=bool(
                    getattr(sensors, "isp_requested", lambda: False)()
                ),
            )
            register_warp_roots("sensetwin")
            super().__init__(cfg, render_mode, **kwargs)
            self._start_automatic_contacts(automatic_cfg, recorder)
            self._start_audio_source(audio_source_cfg)
            self._validate_spec_against_runtime()
        except Exception:
            _close_failed_recorder(recorder)
            raise

    def _start_automatic_contacts(self, cfg, recorder) -> None:
        if cfg is None:
            return
        from sensetwin.sensors.audio.automatic_contact_runtime import (
            AutomaticContactRuntime,
        )

        recorder.bind_ready()
        from pathlib import Path
        from sensetwin.runtime.telemetry.framed import BinaryChunkSpool
        from sensetwin.runtime.telemetry.records import event_record, with_seq

        def record(name, fields, *, seq):
            return with_seq(event_record(name, fields), seq)

        root = Path.cwd() / "runs" / "automatic-contact-spool" / str(
            id(self))
        generation = [0]

        def factory():
            path = root / f"episode-{generation[0]:08d}"
            generation[0] += 1
            return BinaryChunkSpool(path, chunk_size=128)

        self._automatic_contact_runtime = AutomaticContactRuntime(
            cfg, recorder, spool_factory=factory, record_factory=record)
        self._automatic_contact_runtime.reset()

    def _start_audio_source(self, cfg) -> None:
        from sensetwin.envs.audio_source import start_audio_source

        start_audio_source(self, cfg)

    def _reset_idx(self, env_ids=None, *, env_mask=None):
        """Invalidate prepared audio after the upstream per-environment reset."""
        result = super()._reset_idx(env_ids, env_mask=env_mask)
        if self._audio_source_runtime is not None:
            from sensetwin.envs.audio_source import reset_audio_source

            ids = self._all_env_ids() if env_ids is None else env_ids
            reset_audio_source(self, ids)
        self._reset_audio_diagnostics(env_ids, env_mask)
        return result

    def _reset_audio_diagnostics(self, env_ids, env_mask) -> None:
        """Clear only reset audio lanes, including lazily unused samplers."""
        import numpy as np
        import torch

        ids = self._all_env_ids() if env_ids is None else env_ids
        mask = np.zeros((int(self.num_envs),), dtype=bool)
        mask[np.asarray(_host_mask(ids), dtype=int)] = True
        if env_mask is not None:
            mask &= _host_mask(env_mask)
        device_mask = torch.as_tensor(
            mask, dtype=torch.bool, device=self.device)
        for name in _audio_sensor_names(self.cfg):
            sensor = self.scene[f"audio_{name}"]
            sensor.reset_traces(mask)
            self._reset_audio_device(sensor, device_mask)
    def _reset_audio_device(self, sensor, device_mask) -> None:
        source = getattr(self, "_audio_source_runtime", None)
        owned = source is not None and sensor is source.sensor
        sampler = getattr(sensor, "_device_sampler", None)
        if not owned and sampler is not None:
            sensor.reset_device(device_mask)

    def sensed_group(self, name: str):
        """Return the explicit device-audio group, or defer to legacy paths."""
        from sensetwin.envs.audio_source import audio_source_group

        return audio_source_group(self, name)

    def step(self, *args, **kwargs):
        """Prepare opted-in audio before physics, then drain solved contacts."""
        from sensetwin.envs.audio_source import prepare_audio_source

        prepare_audio_source(self)
        self.prepare_automatic_contacts()
        result = super().step(*args, **kwargs)
        self.capture_automatic_contacts()
        return result

    def prepare_automatic_contacts(self) -> None:
        """Anchor exact substep clocks at the pre-physics control boundary."""
        runtime = self._automatic_contact_runtime
        recorder = getattr(self, "_automatic_contact_recorder", None)
        if runtime is None or recorder is None:
            return
        if not getattr(recorder, "capture_substeps", False):
            return
        steps = float(self.sim.get_physics_step_count())
        now = steps * float(self.cfg.sim.dt)
        recorder.seek_acoustic_clock(now, runtime.sample_index)

    def capture_automatic_contacts(
        self, time_s: float | None = None, duration_s: float | None = None,
    ) -> None:
        """Drain solved contacts after physics; never called in-graph."""
        runtime = self._automatic_contact_runtime
        if runtime is None:
            return
        now, duration = _automatic_contact_clock(self, time_s, duration_s)
        runtime.capture(self.sim.physics_manager, now, duration)

    def save_automatic_contacts(self, path) -> None:
        """Save captured automatic-contact evidence when enabled."""
        runtime = self._automatic_contact_runtime
        if runtime is not None:
            runtime.save(path)

    def reset(self, *args, **kwargs):
        """Clear capture history after the upstream reset chain."""
        result = super().reset(*args, **kwargs)
        runtime = self._automatic_contact_runtime
        if runtime is not None:
            runtime.reset()
        return result

    def close(self) -> None:
        """Release the contact recorder with the environment."""
        runtime = self._automatic_contact_runtime
        self._automatic_contact_runtime = None
        if runtime is not None:
            runtime.close()
        super().close()


def _audio_sensor_names(cfg) -> tuple[str, ...]:
    sensors = getattr(cfg, "sensors", None)
    entries = getattr(sensors, "audio_entries", None)
    if entries is not None:
        return tuple(entry.name for entry in entries())
    return tuple(getattr(sensors, "audio_observe", ()))


def _host_mask(value: Any):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    numpy = getattr(value, "numpy", None)
    return numpy() if callable(numpy) else value


def _close_failed_recorder(recorder) -> None:
    if recorder is not None:
        recorder.close()


def _automatic_contact_clock(env, time_s, duration_s):
    from sensetwin.envs.sensed import simulation_time

    now = simulation_time(env) if time_s is None else float(time_s)
    duration = _control_duration(env) if duration_s is None else duration_s
    return now, float(duration)


def _control_duration(env) -> float:
    return float(env.cfg.sim.dt) * float(env.cfg.decimation)


class ManipulationTaskEnv(
    _SceneBuild, _Channels, _DeviceState, _ResetChain, _AppearanceDraw, _EpisodeRecord, ManagerTaskEnv
):
    """The warp-first manipulation environment: robot, objects, reset, settle and episode bookkeeping.

    A family subclasses this and states four things — its task class, its objects, and which bodies take the
    hydroelastic and full-dimension contact models — plus two methods: where its objects are parked while the plant
    settles, and how a reset samples them. Everything else is here:

    * **the device arrays the MDP reads**, allocated once and never re-bound, so their pointers stay stable across
      CUDA-graph capture: the slot arrays, the goal, the success counters and the episode clock. Torch tensors are
      allocated first and the warp arrays are zero-copy views of them, so Python-side writes during reset — which
      happens outside the captured manager stages — are immediately visible to the kernels with no copy step.
    * **the settle**: a position servo holds the arm where its own spring balances the arm's weight, not where the task
      names it, so the pose the plant actually holds is *measured* once, with the objects parked, and every later reset
      is re-based onto it.
    * **the objects' poses** are *not* copied into task-owned buffers. Each object is its own ``RigidObject`` asset, so
      the kernels read the simulation's own bindings through :meth:`object_pose_warps` / :meth:`object_vel_warps` and
      select by slot — nothing is gathered per step.
    * **the episode record**, taken before the upstream reset chain because that is the last moment the success latch,
      the step counter and the episode return still describe the episode that just ended.

    Required by the env contract in :mod:`tasks.mdp.state`: ``object_names``, ``object_pose_warps()``,
    ``object_vel_warps()``, ``target_slot_wp``, ``reference_slot_wp``, ``side_sign_wp``, ``reference_reset_pos_wp``,
    ``success_hold_wp``, ``first_success_step_wp``, ``step_count_wp``, ``finger_joint_ids_wp``, ``ee_body_id``.
    """

    task_class: ClassVar[type] = Task
    """The task object this family runs; its spec is what the environment validates itself against."""

    object_names: ClassVar[tuple[str, ...]] = ()
    """Scene asset names of the objects, in **slot order**: slot ``0`` is the object that moves."""

    object_slots: ClassVar[tuple[str, ...]] = ()
    """The asset names the MDP's **slot-selecting kernels** address, in slot order; empty means :attr:`object_names`.

    Three of them, always, because a warp kernel's signature is compiled from the arrays it is given and
    :func:`tasks.mdp.state.select_object_pose` takes three (see that module). A task with fewer objects than slots
    repeats one: the cube-in-plate family names its third slot ``plate`` again, and nothing ever selects it.
    """

    hydroelastic_bodies: ClassVar[tuple[str, ...]] = ()
    """Body-label substrings whose colliders take Newton's hydroelastic contact model (pads plus objects)."""

    contact_dimension_bodies: ClassVar[tuple[str, ...]] = ()
    """Body-label substrings whose colliders get a full contact dimension (the objects alone)."""
