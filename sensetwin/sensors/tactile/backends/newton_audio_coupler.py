"""The coupler a soft-acoustic specimen runs on, and the sub-step seam its clip springs need.

The specimen is a VBD body, the tool that loads it is a rigid body, and the two meet through a set of breakable springs
(:func:`sensetwin.sensors.tactile.backends.newton_audio_soft.attachments`). Under the old hand-rolled manager those
springs were written into ``state.body_f``/``state.particle_f`` inside a loop that also stepped the two solvers itself.
Under the coupler the loop belongs to upstream, so the writes move to its per-substep seam: :meth:`_before_coupled_step`
runs *before* the coupler distributes the state to its entries, which is the only moment a force written on the
top-level state reaches both sub-solvers, and :meth:`_after_coupled_step` reads the specimen's momentum change for the
load meter.

**One thing the old loop did that this one states explicitly.** It re-collided every sub-step
(``_step_two_way``'s ``cls._collision_pipeline.collide``). A coupler step is given the buffer the manager collided before
the sub-step loop, so the same refresh is made here — the specimen's material is measured at that cadence, and a once
per physics tick contact set is a different instrument.

**And the load meter changes source.** The old one read ``state.body_f`` before the rigid solve: the spring load plus
whatever the hand-written reaction kernel had injected. Under the coupler the particle-against-rigid contact is resolved
inside the soft solve, so a pre-step force is no longer the whole load. The meter therefore reads the specimen's
momentum change over the sub-step, minus gravity, which is the load actually applied to it. It is a different number
from the old one — the same physics, measured after the solve instead of before it.
"""

from __future__ import annotations

from typing import Any

from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sensors.tactile.backends.newton_audio_kernels import (
    apply_attachment_forces,
    launch_attachments,
    launch_tool_load,
)
from sensetwin.sensors.tactile.backends.newton_audio_soft import (
    AUDIO_SELF_CONTACT_RADIUS,
)
from sensetwin.sensors.tactile.backends.newton_coupler import (
    ENTRY_RIGID,
    ENTRY_SOFT,
    PRESSABLE_BODIES,
    coupler_base_class,
    rigid_entry_solver_cfg,
)

__all__ = [
    "MANAGER_CLASS_NAME",
    "MANAGER_CLASS_TYPE",
    "audio_physics_matches",
    "configure",
    "manager_class",
]

_MANAGER: Any = None
"""The manager class :func:`manager_class` builds, cached [-]; see that function for why it is built lazily."""

MANAGER_CLASS_NAME: str = "NewtonCoupledAudioManager"
"""The name the manager is published under, and the ``class_type`` an audio task's physics block states [-].

A string rather than the class object, for the reason :func:`manager_class` gives.
"""

MANAGER_CLASS_TYPE: str = f"{__name__}:{MANAGER_CLASS_NAME}"
"""``module:attribute`` for that name [-], the form every other solver in this stack states its manager in."""


def manager_class() -> Any:
    """Returns the audio manager, built on first use and subclassed for the two seams upstream leaves open.

    Upstream's coupler owns the solve, the entries, reset, model-change forwarding and contact preparation. A specimen
    needs two things on top: the attachment kernel's forces written before the state is distributed
    (:meth:`_before_coupled_step`), and the load meter read after the solve (:meth:`_after_coupled_step`). Both are the
    same seam the pad uses for its carry, which is why this class is a sibling of
    :func:`sensetwin.sensors.tactile.backends.newton_pad_solver.manager_class` rather than a second build.

    ``audio_binding`` is a class attribute rather than a global because one process builds one specimen and one manager;
    :class:`~sensetwin.sensors.tactile.backends.newton_audio_soft.SoftBinding` assigns it when the model is ready, so
    the manager can stay a pure class.

    Built here rather than declared at module scope because it subclasses an upstream class, and this module is imported
    by every ``SensorCfg`` construction (through the kind registry): a class is cheap and the import behind it is not.
    """
    global _MANAGER
    if _MANAGER is None:
        class NewtonCoupledAudioManager(coupler_base_class()):  # type: ignore[misc, valid-type]
            """The coupler manager with a specimen's clip loads and its load meter.

            The name is load-bearing rather than descriptive: ``InteractiveScene`` dispatches on it
            (``sim.physics_manager.__name__.lower().startswith("newton")``) and refuses anything else as an unsupported
            physics backend, so a subclass of a Newton manager has to be called one.
            """

            _audio_soft = True
            """Tells :class:`SoftEnv` that this is the manager its clip springs belong to."""

            audio_binding: Any = None
            """The :class:`SoftBinding` whose arrays this step writes and reads [-]; assigned at ``PHYSICS_READY``."""

            @classmethod
            def _before_coupled_step(cls, state_in: Any, substep_dt: float) -> None:
                """Writes the clip springs into the state the coupler is about to distribute.

                The old loop collided every sub-step before it wrote the springs; the buffer the manager collided before
                the sub-step loop is refreshed here for that reason, and the forces are written after the refresh so
                the contact set and the loads describe the same sub-step.
                """
                from sensetwin.sim.backends.newton_contact_snapshot import (
                    preserve_solved_contact_pre_step,
                )
                preserve_solved_contact_pre_step(state_in)
                binding = cls.audio_binding
                if binding is None or substep_dt <= 0.0:
                    return
                NewtonManager = resolve_symbol("NewtonManager")[0]
                pipeline = getattr(NewtonManager, "_collision_pipeline", None)
                if pipeline is not None:
                    pipeline.collide(state_in, NewtonManager._contacts)
                state_in.clear_forces()
                launch_attachments(binding, state_in)
                apply_attachment_forces(binding, state_in)

            @classmethod
            def _after_coupled_step(cls, state_in: Any, state_out: Any, substep_dt: float) -> None:
                """Captures solved contacts, then accumulates the audio load."""
                from sensetwin.sim.backends.newton_contact_snapshot import (
                    capture_solved_contacts,
                )
                capture_solved_contacts(
                    state_in, substep_dt, state_post=state_out,
                    solver=cls._entry_solvers.get(ENTRY_RIGID))
                binding = cls.audio_binding
                if binding is None or substep_dt <= 0.0:
                    return
                launch_tool_load(
                    binding,
                    state_in,
                    state_out,
                    substep_dt,
                    cls.get_model(),
                )

        _MANAGER = NewtonCoupledAudioManager
        globals()[MANAGER_CLASS_NAME] = _MANAGER
        from sensetwin.sim.backends import newton_capture

        newton_capture.keep_own_window(_MANAGER)
    return _MANAGER


def audio_physics_matches(physics: Any) -> bool:
    """Returns whether ``physics`` already names this manager and the proxy coupling [-].

    The audio block is built once by ``SoftCfg.__post_init__``; a caller that re-applies it (a tool that rebuilds a
    config, a test) gets the same block rather than a second one wrapped around the first.
    """
    solver_cfg = getattr(physics, "solver_cfg", None)
    CouplerProxyCfg = resolve_symbol("CouplerProxyCfg")[0]
    return (
        isinstance(solver_cfg, CouplerProxyCfg)
        and str(getattr(physics, "class_type", "") or "") == MANAGER_CLASS_TYPE
    )


def configure(
    physics: Any,
    *,
    iterations: int = 12,
    self_contact_radius: float = AUDIO_SELF_CONTACT_RADIUS,
) -> Any:
    """Returns a task's physics block with the coupler a soft specimen needs, everything else as it was.

    The specimen is a *volumetric* soft body, so the rigid entry is the task's own MJWarp block — the same object, so
    the robot and the tool keep the physics they were measured with — and the soft entry is VBD with the specimen's own
    self-contact. The two entries are coupled by the same directed proxy a pad uses, naming the tool, the support and
    the fingers as the bodies the particles may press.

    Self-contact is stated on the **soft entry's** config, not on a manager field: it is a solver property, and the
    entry is the only object that holds that solver.

    Args:
        physics: The task's :class:`~isaaclab_newton.physics.NewtonCfg`.
        iterations: VBD iterations per sub-step [-].
        self_contact_radius: Particle self-contact radius [m].

    Returns:
        A new ``NewtonCfg`` whose ``class_type`` is this module's manager.
    """
    manager_class()
    if audio_physics_matches(physics):
        return physics

    NewtonCfg = resolve_symbol("NewtonCfg")[0]
    CouplerEntryCfg = resolve_symbol("CouplerEntryCfg")[0]
    CouplerProxyCfg = resolve_symbol("CouplerProxyCfg")[0]
    CouplerProxyMappingCfg = resolve_symbol("CouplerProxyMappingCfg")[0]
    VBDSolverCfg = resolve_symbol("VBDSolverCfg")[0]

    soft = VBDSolverCfg(
        iterations=int(iterations),
        particle_enable_self_contact=True,
        particle_self_contact_radius=float(self_contact_radius),
        particle_self_contact_margin=float(self_contact_radius),
    )
    entries = [
        CouplerEntryCfg(
            name=ENTRY_RIGID,
            solver_cfg=rigid_entry_solver_cfg(physics.solver_cfg),
            bodies=[".*"],
            include_body_shapes=False,
            include_static_shapes=False,
        ),
        CouplerEntryCfg(
            name=ENTRY_SOFT,
            solver_cfg=soft,
            all_particles=True,
            include_static_shapes=True,
        ),
    ]
    proxies = [
        CouplerProxyMappingCfg(
            source=ENTRY_RIGID,
            destination=ENTRY_SOFT,
            bodies=[PRESSABLE_BODIES],
            mode="lagged",
            proxy_relaxation=1.0,
            collision_pipeline=None,
        )
    ]
    solver_cfg = CouplerProxyCfg(
        class_type=MANAGER_CLASS_TYPE,
        entries=entries,
        proxies=proxies,
        iterations=1,
    )
    return NewtonCfg(
        num_substeps=physics.num_substeps,
        debug_mode=physics.debug_mode,
        use_cuda_graph=physics.use_cuda_graph,
        solver_cfg=solver_cfg,
        collision_cfg=physics.collision_cfg,
        default_shape_cfg=physics.default_shape_cfg,
    )
