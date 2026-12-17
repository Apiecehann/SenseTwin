"""The task's own half of a config: what it is, how long an episode is, and what it needs from the simulation.

:class:`TaskMetaCfg`, :class:`EpisodeCfg` and :class:`PhysicsRequirementCfg` are the fields a task declares about
itself, and :class:`TaskCfg` and :class:`ManagerTaskCfg` are the classes those fields are mixed into: the
workflow-agnostic base, and the manager-workflow one a task family subclasses. They are separate from
:mod:`tasks.cfg_sensors` because a sensor block is a statement about the scene rather than about the task.
"""

from __future__ import annotations

import math

from sensetwin.sim.backends import ManagerBasedRLEnvCfg, configclass
from sensetwin.envs.appearance import AppearanceCfg
from sensetwin.envs.cfg_sensors import SensorsCfg

@configclass
class TaskMetaCfg:
    """Identity and requirements of a task.

    Attributes:
        task_id: Registered task id, e.g. ``"OSL-MoveCup-Franka-Warp-v0"``.
        version: Semantic version of the task's semantics.
        workflow: ``"manager"`` (MDP composed in config) or ``"direct"`` (hand-written step loop).
        description: One-line human description.
        tags: Free-form tags for filtering sweeps.
        requires: Capability strings needed to instantiate the task at all, e.g. ``("newton.mjwarp",)``.
        forbidden_sensor_kinds: Sensor kinds this task cannot support for its
            robot/end-effector; configuration validation refuses entries of
            these kinds before an environment is built.
    """

    task_id: str = "OSL-Task-Warp-v0"
    version: str = "0.1.0"
    workflow: str = "manager"
    description: str = ""
    tags: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    forbidden_sensor_kinds: tuple[str, ...] = ()


@configclass
class EpisodeCfg:
    """Episode contract.

    Attributes:
        length_s: Episode length [s]. The environment derives ``max_episode_length`` from this and the step size.
        is_finite_horizon: Whether time-outs bootstrap as terminal (upstream ``is_finite_horizon``).
        success_hold_s: How long the success predicate must hold before it latches [s].
    """

    length_s: float = 5.0
    is_finite_horizon: bool = False
    success_hold_s: float = 1.0

    def success_hold_steps(self, step_dt: float) -> int:
        """Minimum consecutive control samples for the requested duration [s]."""
        if not math.isfinite(self.success_hold_s) or self.success_hold_s < 0:
            raise ValueError("episode.success_hold_s must be finite and non-negative")
        if not math.isfinite(step_dt) or step_dt <= 0:
            raise ValueError("the control period must be finite and positive")
        samples = self.success_hold_s / step_dt
        # Division can put an exact boundary one ULP above its integer (e.g. 23/30 s).
        return max(1, math.ceil(math.nextafter(samples, -math.inf)))


@configclass
class PhysicsRequirementCfg:
    """What a task needs from the simulation it runs in — a *declaration*, not a setting.

    The simulation's resolution is the instance's to choose (:class:`sim.config.InstanceCfg`), because one process holds
    one simulation and two tasks therefore cannot have different timesteps. What a task *can* say is how finely its
    contact has to be resolved and at what rate its controller is written, and
    :meth:`sim.config.InstanceCfg.verify` refuses a resolution that does not deliver it. That turns each measured
    constraint into something a run cannot violate by accident.

    Attributes:
        control_hz: Control rate the task's controller is written for [Hz]. Not a preference: this task's scripted controller
            expresses its pacing per control step, so a simulation that held a different rate would run a different
            controller. ``0`` means "any".
        contact_hz: Frequency of the task's stiffest contact [Hz], or ``0`` for a task with no measured contact bound.
        min_contact_samples: Physics steps per period of :attr:`contact_hz`, at least [-]. ``0`` means "any".
        max_solver_us: Coarsest solver step the contact survives [us], or ``None`` for "any". This is an *upper* bound on
            the step, so it is the requirement that refuses a resolution which is too coarse — the opposite direction
            from the other three, and the reason the field is named after the failure rather than the quantity.
    """

    control_hz: float = 30.0
    contact_hz: float = 0.0
    min_contact_samples: float = 0.0
    max_solver_us: float | None = None


@configclass
class TaskCfg:
    """Workflow-agnostic task fields, mixed with the upstream environment config class.

    Attributes:
        meta: Task identity and requirements.
        episode: Episode contract.
        sensors: Every sensor this task declares, and what each one is (`docs/02-tasks` §13); a recording draws the
            cameras among them.
        appearance: What the scene looks like — the light rig and the per-object paint — and what an episode may vary
            about it; off by default, so a task that names nothing draws exactly what it always did.
        physics_requirement: What this task needs from the simulation; the instance supplies and checks it.
    """

    meta: TaskMetaCfg = TaskMetaCfg()
    episode: EpisodeCfg = EpisodeCfg()
    sensors: SensorsCfg = SensorsCfg()
    appearance: AppearanceCfg = AppearanceCfg()
    physics_requirement: PhysicsRequirementCfg = PhysicsRequirementCfg()

    def validate_config(self) -> None:
        """Refuse sensor entries the task declares unsupported."""
        forbidden = set(self.meta.forbidden_sensor_kinds)
        rejected = tuple(
            entry for entry in self.sensors.entries if entry.kind in forbidden
        )
        if not rejected:
            return
        entries = ", ".join(
            f"{entry.kind} sensor {entry.name!r}" for entry in rejected
        )
        raise ValueError(
            f"{self.meta.task_id} forbids {entries} for this robot/end-effector. "
            "Remove the entries or choose a supported task/robot before "
            "building the environment. Collection can disable preset tactile "
            "sensors with `--no-tactile`."
        )


@configclass
class ManagerTaskCfg(TaskCfg, ManagerBasedRLEnvCfg):
    """Default workflow: MDP terms selected and composed in config, driven by the warp-first manager env."""
