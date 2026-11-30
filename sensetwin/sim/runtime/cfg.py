"""Module 08 — the runtime instance: what a **process** owns rather than a task.

Design: ``docs/08-runtime.md``. The module exists because of two facts about the stack underneath it, both of
which were verified rather than assumed:

* **One process holds one live simulation.** IsaacLab's ``SimulationContext`` is a process-wide singleton — its
  ``__new__`` returns the live instance if there is one — and ``NewtonManager`` keeps the builder, the model, the solver
  and both states in *class* attributes. Building a second environment while the first is alive therefore does not give
  you a second simulation; it gives you a second environment talking to the first one's model. ``env.close()`` releases
  the singleton (``ManagerBasedEnv.close`` calls ``sim.clear_instance()``), which is what makes *sequential* environments
  in one process — every diagnostic and every integration test in this repository does it — legitimate.
* **How many environments run at once, at what resolution, on what device, is one decision for the whole process.** Two
  tasks cannot hold different physics timesteps inside one simulation, and no task can decide how much of the GPU the
  run is allowed to use.

So the parameters that belong to the *simulation* live here, on :class:`InstanceCfg`, and not on a task config:

======================================  ==========================================================================
``device``, ``cuda_graph``              where and how the solver runs
``physics_preset``                      the resolution: ``dt``, ``decimation`` and ``num_substeps`` together
``num_envs``                            how wide the run is — the parallelism the user asked for
``seed``                                the run's sampling, shared by every environment in the wave
``viewer``/``viewer_envs``/``viewer_port``  what, if anything, is drawing it
======================================  ==========================================================================

What deliberately stays on the task config: the **scene** (which robot, which objects, which plant, which contact model)
and the MDP. The line is not arbitrary — a wave shares one scene by definition, so a scene-level choice cannot conflict
inside a wave, while a simulation-level one can. Where a task's physical model *is* simulation-global anyway (the contact
model reaches the builder through a ``MODEL_INIT`` callback), the runner checks that every slot in a wave agrees on it
rather than pretending each task owns it; see :mod:`runtime.instance`.

**A task declares what it needs; the instance supplies it.** :class:`PhysicsPreset` names a resolution, a task carries a
:class:`~tasks.cfg.PhysicsRequirementCfg` saying how finely its contact has to be sampled, and
:meth:`InstanceCfg.verify` refuses a supply that does not meet a slot's need. That is where the cheap arm —
120 Hz, which samples this task's contact 2.5 times per period — stopped being a docstring and became a configuration
that cannot be run by accident.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from sensetwin.sim.deps import configclass

__all__ = [
    "DEFAULT_PHYSICS_PRESET",
    "PHYSICS_PRESETS",
    "InstanceCfg",
    "InstanceSpecError",
    "PhysicsPreset",
]

DEFAULT_PHYSICS_PRESET: str = "precise"
"""The preset a run gets when it does not name one. See :func:`InstanceCfg.preset`."""


@dataclass(frozen=True, slots=True)
class PhysicsPreset:
    """A named resolution: the rate the contact is rebuilt at, and the step the integrator takes inside it.

    Two numbers, because they are the two things the resolution sweeps separated and the two that can be got wrong
    independently:

    * the **physics rate** — how often the collision pipeline rebuilds its contact manifold, and how often the arm's
      servo is evaluated. Measured, this moves the grasp *not at all* between 120 and 600 Hz, so it is chosen for
      sampling margin rather than for a result;
    * the **solver step** — ``dt / num_substeps``, the step the integrator advances. Its plateau is 170-210 us: eight
      sub-steps at 600 Hz is already on it, ten is on it, and four times finer than that (52.1 us) buys nothing
      measurable and one placed object fewer.

    Deriving ``decimation`` and ``num_substeps`` rather than listing them is what makes two settings comparable: both
    hold the control rate at :attr:`control_hz` and both hold the solver step at :attr:`solver_us`, so the only quantity
    either one moves is the contact pitch.

    Attributes:
        name: The value :attr:`InstanceCfg.physics_preset` takes.
        physics_hz: Physics steps per second [Hz] — the collision pipeline's pitch.
        solver_us: The integrator's own step [us].
        control_hz: The control rate the preset holds [Hz]. Not a knob: the scripted controller's pacing is expressed **per
            control step** (``control.scripted.REFERENCE_STEP`` is metres per step, ``LIFT_SPEED`` is metres per step), so
            a preset that moved the control rate would be a different controller rather than a different resolution of
            this one. ``decimation`` is derived to hold it.
    """

    name: str
    physics_hz: float
    solver_us: float
    control_hz: float = 30.0

    @property
    def physics_dt(self) -> float:
        """Physics timestep [s] — ``1 / physics_hz``."""
        return 1.0 / self.physics_hz

    @property
    def solver_dt(self) -> float:
        """The integrator's step [s] — ``solver_us`` in seconds."""
        return self.solver_us * 1e-6

    @property
    def num_substeps(self) -> int:
        """Solver sub-steps per physics step [-] — what holds :attr:`solver_dt`."""
        return max(1, round(self.physics_dt / self.solver_dt))

    @property
    def decimation(self) -> int:
        """Physics steps per control step [-] — what holds the control rate at :attr:`control_hz`."""
        return max(1, round(self.physics_hz / self.control_hz))

    @property
    def control_dt(self) -> float:
        """Control period [s] — ``physics_dt * decimation``, :attr:`control_hz` in seconds."""
        return self.physics_dt * self.decimation

    @property
    def collision_hz(self) -> float:
        """How often the collision pipeline rebuilds its manifold [Hz] — the physics rate itself.

        ``NewtonManager._simulate_full`` calls ``collide()`` once per physics step and then runs ``num_substeps``
        solver steps against that manifold, so the pitch is ``1 / dt`` however many sub-steps follow it.
        """
        return self.physics_hz

    @property
    def solver_steps_per_control(self) -> int:
        """Solver steps inside one control step [-] — ``decimation * num_substeps``."""
        return self.decimation * self.num_substeps

    @property
    def collisions_per_control(self) -> int:
        """Collision rebuilds inside one control step [-] — ``decimation``, and the only cost either setting moves."""
        return self.decimation

    def samples_per_period(self, contact_hz: float) -> float:
        """Returns physics steps per period of a contact of frequency *contact_hz* [-].

        The sampling margin, as a **ratio** and not a Nyquist bound: a stiff contact is not a linear spring, so what the
        ratio says is "how many samples describe the surface the solver presses against", which is what
        :class:`~tasks.cfg.PhysicsRequirementCfg` asks a preset to provide.

        Args:
            contact_hz: The contact's own frequency [Hz].

        Returns:
            Physics steps per contact period [-].
        """
        return self.physics_hz / contact_hz


PHYSICS_PRESETS: dict[str, PhysicsPreset] = {
    "precise": PhysicsPreset(name="precise", physics_hz=600.0, solver_us=166.7),
    "approximate": PhysicsPreset(name="approximate", physics_hz=300.0, solver_us=166.7),
}
"""The two named resolutions. See :attr:`InstanceCfg.physics_preset` for what each is for and what it was measured on.

**A finer step than 166.7 us is measured and not shipped.** A task can now make its *objects* stiffer than Newton's
contact default (``tasks.cfg.ManipulationTaskCfg.contact_ke``) -- the cube-in-plate family asks for 100x it -- and a
stiffer spring wants a finer integrator: on the shipped plate's placement, 4 of 6 attempts latch at 166.7 us against
**14 of 16** at 55.6 us (30 sub-steps), with the metre-scale throws gone at both. That arm was measured at roughly
**2.5x** the cost per control step (``docs/04-hardware`` §5.1), which is out of budget, so the default stays here and the
object contact runs under-sampled by the *collision pipeline* instead: 600 Hz rebuilds the manifold 2.5 times per period
of its 241 Hz spring (the integrator's own sampling is 25 steps per period and is not the constraint). A preset that
buys it is a config change away -- ``PhysicsPreset(name="stiff", physics_hz=600.0, solver_us=55.6)`` -- and the numbers
above are what it is worth.
"""


class InstanceSpecError(RuntimeError):
    """Raised when an instance cannot honour what a task slot asked for.

    Attributes:
        violations: One human-readable line per unsatisfied requirement.
    """

    def __init__(self, violations: tuple[str, ...] | list[str], *, context: str = ""):
        self.violations = tuple(violations)
        head = f"{context}: " if context else ""
        super().__init__(head + "the instance does not satisfy " + "; ".join(self.violations))


@configclass
class InstanceCfg:
    """Everything the process owns, and nothing the task does.

    A run applies one of these to whatever task config it is about to build (:meth:`apply`), which is what keeps the
    resolution, the width, the device and the seed out of the task config and in one place that can be recorded next to
    it. A bare task config is still runnable: ``MoveCupCfg.__post_init__`` applies ``InstanceCfg()``, so the defaults
    below are what every diagnostic and unit test in this repository has always run with.

    Attributes:
        device: Device the simulation runs on, e.g. ``"cuda:0"``.
        num_envs: How many environments this instance gives a slot [-]. The parallelism decision, and the reason a run
            no longer needs several Python processes to fill a GPU: one process steps this many worlds in one call.
            ``1`` is the honest default for a *config* — a task config describes one environment — and a run raises it.
            A plan overrides it per wave with the sum of its slots' widths (`runtime.instance` calls
            :meth:`apply` with that total), so one simulation holds every slot's share.
        physics_preset: Which named resolution to run: ``"precise"`` (the default) or ``"approximate"``.

            The two differ in **exactly one thing** — how often the collision pipeline rebuilds its contact manifold
            (600 Hz against 300 Hz) — and share the integrator's step (166.7 us), the control rate (30 Hz) and the
            measured contact laws, so neither is a half-applied setting and the difference between them isolates the
            pitch. :meth:`apply` writes all four numbers from the name, so the table below and the configuration cannot
            drift apart.

            =================  =========  ============  ====================  =============  ================
            setting            physics    decimation    collision pitch       solver step    measured cost
            =================  =========  ============  ====================  =============  ================
            ``"precise"``      600 Hz     20            600 Hz (12.5x)        166.7 us       30.2 s / cycle
            ``"approximate"``  300 Hz     10            300 Hz (6.25x)        166.7 us       26.9 s / cycle
            =================  =========  ============  ====================  =============  ================

            The parenthesised ratio is physics steps per period of the task's contact frequency, which is what "enough"
            means for a stiff contact; the cost is one eight-cycle probe arm, which is deterministic to 0.1 s.

            **``precise`` is not the finest setting that exists, and that is the point of the name.** It is the finest
            at which every knob is either measured to matter or measured to be *past its plateau*, which is a different
            claim from "the most expensive". The solver step's plateau is 170-210 us: eight sub-steps at 600 Hz is on
            it, ten is on it, and 52.1 us over 160 sub-steps reads the same wedge, costs 3.3x and placed one object
            fewer. Four points on the contact-pitch axis — 120, 240, 300 and 600 Hz — are indistinguishable on the
            grasp in the hand frame; 600 against 120 at the *same* solver step reads 2.3 deg of blocked wedge against
            2.1. So the pitch is chosen for sampling margin, and 600 Hz buys 12.5 samples per contact period against the
            reference example's own 6.25. Nothing finer has been measured to be better, and one thing finer was measured
            to be worse.

            **``approximate`` is the cheap arm adjusted, not as it was measured.** The cheap arm was **120 Hz** with 40
            sub-steps: 32 % faster and a tie on the grasp, but it samples a 48 Hz contact **2.5 times per period**,
            which the hardware module's own notes have called marginal by construction since the point-contact era.
            Most of that 32 % was the collision pipeline — the cost model has a collision rebuild at 2.8 solver
            sub-steps — so raising the pitch to 300 Hz and holding the solver step buys 6.25 samples per period, which
            is exactly the pitch Newton's own hydroelastic manipulation example runs (``frame_dt = 1/60`` with
            ``collide_substeps = 2``), and keeps 11 % of the saving. The 120 Hz arm is not merely undefaulted, it is
            *refused*: a task's requirement is checked against the preset through :meth:`violations`.
        cuda_graph: Whether the physics manager captures its step in a CUDA graph. On by default, because it is what the
            task ships and what the evaluation tier runs: it measures 3.0x faster (4 min 55 s against 14 min 58 s
            over sixteen cycles) and is *its own physical realisation* — one cycle in sixteen diverges from the eager
            path on byte-identical layouts. That does not make it worse; it makes it a condition to hold constant, which
            is what the flag is for. **A request rather than a guarantee, and one an app-hosted run on this platform
            cannot have**: a camera-enabled app takes the stack's Fabric-sync path, whose RTX-compatible capture loads
            the CUDA runtime by a Linux name that does not resolve here, so the solver runs eagerly whatever this says
            (`docs/04-hardware` §10.3). Which realisation a recording is of is therefore as much the backend's as this
            flag's, and a run's own ``config.json`` is not where that is answered.
        seed: The run's seed, written to every slot's config. One number for the whole wave: it decides the cup layouts,
            the reset noise and the controller's own sampling, and two slots that need different sampling say so with their
            own seed (see :class:`runtime.plan.TaskSlot`).
        viewer: Visualizer backend name, or ``"none"``. Data rather than an object, so this config stays importable and
            serializable without the visualizer package: :meth:`apply` resolves the name through
            :func:`visualization.viewer_cfg` at the moment it writes the scene.
        viewer_envs: How many environments the viewer draws [-]. A vectorised scene is unreadable — and slow — when all
            of it is drawn.
        viewer_port: Override the backend's serving port, or ``None`` for its own default.
        viewer_record_to: Path the viewer should record to, for a backend that records (``rerun``), or ``None``. A path
            rather than a bool because the run directory owns where its artefacts go.
    """

    device: str = "cuda:0"
    num_envs: int = 1
    physics_preset: str = DEFAULT_PHYSICS_PRESET
    cuda_graph: bool = True
    seed: int = 7
    viewer: str = "none"
    viewer_envs: int = 1
    viewer_port: int | None = None
    viewer_record_to: str | None = None

    def preset(self) -> PhysicsPreset:
        """Returns the named :class:`PhysicsPreset`.

        Returns:
            The preset this instance runs at.

        Raises:
            InstanceSpecError: If :attr:`physics_preset` names no preset.
        """
        preset = PHYSICS_PRESETS.get(self.physics_preset)
        if preset is None:
            raise InstanceSpecError(
                [f"physics_preset={self.physics_preset!r} is not one of {sorted(PHYSICS_PRESETS)}"],
                context="instance",
            )
        return preset

    def violations(
        self, requirements: Mapping[str, Any], *, preset: PhysicsPreset | None = None
    ) -> tuple[str, ...]:
        """Reports every way this instance fails to meet what the given slots asked for.

        The requirements are read by attribute, so a task's :class:`~tasks.cfg.PhysicsRequirementCfg` is one without
        this module importing the task layer: a task declares the need, the instance checks the supply. Each entry of
        *requirements* is a slot name and the requirement object it declared.

        Args:
            requirements: Slot name to requirement object, where the object carries ``control_hz``, ``contact_hz``,
                ``min_contact_samples`` and ``max_solver_us``. Missing attributes are read as "no requirement".
            preset: Preset to check against; defaults to :meth:`preset`.

        Returns:
            One line per violation, in slot order, empty when the instance satisfies everyone.
        """
        resolved = preset if preset is not None else self.preset()
        found: list[str] = []
        for slot, requirement in requirements.items():
            want_hz = getattr(requirement, "control_hz", None)
            if want_hz is not None and abs(float(want_hz) - resolved.control_hz) > 1e-9:
                found.append(
                    f"slot {slot!r} needs a {float(want_hz):g} Hz control rate, and preset "
                    f"{resolved.name!r} holds {resolved.control_hz:g} Hz"
                )
            contact_hz = float(getattr(requirement, "contact_hz", 0.0) or 0.0)
            min_samples = float(getattr(requirement, "min_contact_samples", 0.0) or 0.0)
            if contact_hz > 0.0 and min_samples > 0.0:
                samples = resolved.samples_per_period(contact_hz)
                if samples + 1e-9 < min_samples:
                    found.append(
                        f"slot {slot!r} needs {min_samples:g} samples per period of a {contact_hz:g} Hz contact, and "
                        f"preset {resolved.name!r} gives {samples:.2f} ({resolved.physics_hz:g} Hz physics)"
                    )
            max_us = getattr(requirement, "max_solver_us", None)
            if max_us is not None and resolved.solver_us > float(max_us) + 1e-9:
                found.append(
                    f"slot {slot!r} needs a solver step of at most {float(max_us):g} us, and preset "
                    f"{resolved.name!r} takes {resolved.solver_us:g} us"
                )
        return tuple(found)

    def verify(
        self, requirements: Mapping[str, Any], *, context: str = "instance", preset: PhysicsPreset | None = None
    ) -> None:
        """Raises unless every slot's requirement is met.

        Args:
            requirements: Slot name to requirement object; see :meth:`violations`.
            context: Prefix for the error message, e.g. the task id being checked.
            preset: Preset to check against; defaults to :meth:`preset`. Passed so a caller can ask "would this task
                run at that resolution?" without building an instance for it.

        Raises:
            InstanceSpecError: If any requirement is unsatisfied.
        """
        found = self.violations(requirements, preset=preset)
        if found:
            raise InstanceSpecError(found, context=context)

    def apply(self, cfg: Any, *, num_envs: int | None = None) -> Any:
        """Writes every instance-level parameter onto a task config, and returns it.

        The single writer of these fields: after this call the task config describes the simulation this instance will
        actually build. The values written are exactly the ones :mod:`runtime` owns — the solver's timestep, sub-step
        count and device, the capture flag, the decimation that holds the control rate, the scene width, the seed, and
        the visualizer list when one is named.

        Args:
            cfg: A task config with a ``sim`` and a ``scene`` (see :class:`tasks.cfg.ManagerTaskCfg`).
            num_envs: Width to build instead of :attr:`num_envs`, for a caller that knows better than this config does —
                :mod:`runtime.instance` passes a wave's total, which is the sum over its slots and not the instance's
                default width.

        Returns:
            The same config, for chaining.

        Raises:
            InstanceSpecError: If :attr:`physics_preset` names no preset.
        """
        resolved = self.preset()
        cfg.sim.dt = resolved.physics_dt
        cfg.decimation = int(resolved.decimation)
        cfg.sim.physics.num_substeps = int(resolved.num_substeps)
        cfg.sim.device = self.device
        cfg.sim.physics.use_cuda_graph = bool(self.cuda_graph)
        cfg.scene.num_envs = int(self.num_envs if num_envs is None else num_envs)
        cfg.seed = int(self.seed)
        if self.viewer != "none":
            # Imported here rather than at module scope: the visualizer package resolves four backend config classes
            # from the third-party stack on import, and this module is imported by every task config, which must stay
            # importable (and enumerable) on a machine with no simulator at all.
            from sensetwin.learning.visualization import viewer_cfg

            cfg.sim.visualizer_cfgs = [
                viewer_cfg(
                    self.viewer,
                    visible_envs=self.viewer_envs,
                    port=self.viewer_port,
                    record_to_rrd=self.viewer_record_to,
                )
            ]
        configure_success = getattr(cfg, "configure_success", None)
        if configure_success is not None:
            configure_success()
        return cfg

    def as_dict(self) -> dict[str, Any]:
        """Returns the instance config as a JSON-serializable dictionary, for the run record.

        Returns:
            Field name to value.
        """
        from sensetwin.sim.deps import class_to_dict

        return class_to_dict(self)
