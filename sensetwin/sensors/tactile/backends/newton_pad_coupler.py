"""The pad's coupler manager, and the entries and proxy a padded run states.

A padded run is one model partitioned into a rigid entry (every body, solved by the task's own MJWarp block) and a soft
entry (every particle, solved by VBD), coupled by upstream's ``isaaclab_contrib.coupling``. This module states that
partition and the manager subclass that carries the gel from the per-substep seam; :mod:`newton_pad_solver` states the
two route configs a task chooses between, so a config that declares no pad pays for neither.

The shape ownership is upstream's own rigid-reads-Newton-contacts pattern: the rigid entry names no shapes, which keeps
both its bodies' shapes and the world's statics visible to it while owning none, and the soft entry owns the statics and
every particle. A proxy body brings its geometry into the destination view by itself, so the soft entry must not own it
as well.
"""

from __future__ import annotations

from typing import Any

from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sim.backends.newton_tendon import create_fixed_tendon_control
from sensetwin.sensors.tactile.backends.newton_coupler import (
    ENTRY_RIGID,
    ENTRY_SOFT,
    PRESSABLE_BODIES,
    coupler_base_class,
    rigid_entry_solver_cfg,
)



_MANAGER: Any = None
"""The manager class :func:`manager_class` builds, cached [-]; see that function for why it is not a module-level class."""

MANAGER_CLASS_NAME: str = "NewtonCoupledPadManager"
"""The name the manager is published under, and the ``class_type`` a task's physics block states [-].

A string rather than the class object, for the reason :func:`manager_class` gives.
"""

MANAGER_CLASS_TYPE: str = f"{__name__}:{MANAGER_CLASS_NAME}"
"""``module:attribute`` for that name [-], which is the form every other solver in this stack states its manager in."""


def manager_class() -> Any:
    """Returns the pad manager, built on first use and subclassed for the one seam upstream leaves open.

    Upstream's coupler owns the solve, the entry views, reset, model-change forwarding and contact preparation. What a
    pad needs on top is a **per-substep carry**: a gel's rigid motion is the frame's velocity over one sub-step rather
    than a teleport per physics step, because a contact resolved inside the particle solve reads the particle's step
    over the sub-step from a snapshot the carry has already written past
    (``sensetwin.sensors.tactile.backends.newton_pad``). :meth:`_before_coupled_step` is that seam; it runs before the
    coupler distributes the state, so the velocity and the pin are what the soft entry's predictor and contact law read.

    The contact-sensor slot and the VBD particle-contact capacity are the shared base's
    (:mod:`sensetwin.sensors.tactile.backends.newton_coupler`), so this class adds no build of its own.

    Built here rather than declared at module scope because it subclasses an upstream class, and this module is imported
    by every ``SensorCfg`` construction (through the kind registry): a class is cheap and the import behind it is not, so
    a config that declares no pad must not pay for a solver.
    """
    global _MANAGER
    if _MANAGER is None:

        class NewtonCoupledPadManager(coupler_base_class()):  # type: ignore[misc, valid-type]
            """The coupler manager with a pad's per-substep carry.

            The name is load-bearing rather than descriptive: ``InteractiveScene`` dispatches on it
            (``sim.physics_manager.__name__.lower().startswith("newton")``) and refuses anything else as an unsupported
            physics backend, so a subclass of a Newton manager has to be called one.
            """

            _pads_carry_per_substep = True
            """Tells :func:`sensetwin.sensors.tactile.backends.newton_pad.follow_pads` that the carry is here."""

            @classmethod
            def _build_solver(cls, model: Any, solver_cfg: Any) -> None:
                """Publishes the carry on the canonical manager the pad's follower reads.

                ``follow_pads`` reads ``NewtonManager._pads_carry_per_substep`` from the class it resolves through the
                seam, not from this subclass; a flag set only here would leave the pad teleported **and** carried, which
                is the double increment the two attachment modes exist to avoid.
                """
                super()._build_solver(model, solver_cfg)
                NewtonManager = resolve_symbol("NewtonManager")[0]
                NewtonManager._pads_carry_per_substep = True

            @classmethod
            def _before_coupled_step(cls, state_in: Any, substep_dt: float) -> None:
                """Carries every seated pad by its frame's velocity, then pins its glued face."""
                from sensetwin.sensors.tactile.backends.newton_pad import carry_pads
                from sensetwin.sim.backends.newton_contact_snapshot import (
                    preserve_solved_contact_pre_step,
                )

                carry_pads(state_in, substep_dt)
                preserve_solved_contact_pre_step(state_in)

            @classmethod
            def _after_coupled_step(cls, state_in: Any, state_out: Any,
                                    substep_dt: float) -> None:
                """Captures solved rigid contacts with their pre-step poses."""
                super()._after_coupled_step(
                    state_in, state_out, substep_dt)
                from sensetwin.sim.backends.newton_contact_snapshot import (
                    capture_solved_contacts,
                )
                capture_solved_contacts(
                    state_in, substep_dt, state_post=state_out,
                    solver=cls._entry_solvers.get(ENTRY_RIGID))

            @classmethod
            def create_fixed_tendon_control(cls, articulation: Any) -> Any:
                """Drive tendons through the coupled solve's MJWarp entry."""
                return create_fixed_tendon_control(cls, articulation)

        _MANAGER = NewtonCoupledPadManager
        globals()[MANAGER_CLASS_NAME] = _MANAGER
    return _MANAGER


def _pad_entries(physics: Any, iterations: int) -> list[Any]:
    """Returns the two named entries a padded run is made of [-].

    The rigid entry names every body and **no shapes**: a view whose entry states no shapes keeps every shape of the
    bodies it owns *and* the world's static ones, while owning none — so the table and the object stay visible to the
    rigid solve without duplicating ownership against the soft entry. That is upstream's own pattern for a rigid solver
    that reads Newton's contact buffer (``ur10_particle_push``), and it is what keeps the contact model this task was
    measured with.

    The soft entry owns every particle and the static shapes. It does **not** own the proxy bodies' shapes: a proxy body
    brings its geometry into the destination view by itself, and owning it here as well would put the same finger in the
    soft solve twice.
    """
    CouplerEntryCfg = resolve_symbol("CouplerEntryCfg")[0]
    VBDSolverCfg = resolve_symbol("VBDSolverCfg")[0]
    rigid_cfg = rigid_entry_solver_cfg(physics.solver_cfg)
    return [
        CouplerEntryCfg(
            name=ENTRY_RIGID,
            solver_cfg=rigid_cfg,
            bodies=[".*"],
            include_body_shapes=False,
            include_static_shapes=False,
        ),
        CouplerEntryCfg(
            name=ENTRY_SOFT,
            solver_cfg=VBDSolverCfg(
                iterations=int(iterations),
                particle_enable_self_contact=False,
            ),
            all_particles=True,
            include_static_shapes=True,
        ),
    ]


def _pad_proxies(coupling_mode: str) -> list[Any]:
    """Returns the one directed proxy the proxy route states [-].

    ``collision_pipeline=None`` is not a default: leaving the field at its own
    ``NewtonCollisionPipelineCfg()`` would build a *second* collision pipeline for the destination with Newton's
    ``soft_contact_margin`` default of 10 mm, and a pad's whole contact law lives at 0.25 mm
    (:data:`PAD_SOFT_CONTACT_MARGIN`). Passing ``None`` hands the destination the buffer the outer pipeline filled,
    which is the buffer the rest of the scene is measured against.

    One-way is upstream's ``proxy_relaxation=0`` on a fresh state: source-to-destination motion is kept, feedback is
    zero, so the finger presses the gel and the gel says nothing back.
    """
    CouplerProxyMappingCfg = resolve_symbol("CouplerProxyMappingCfg")[0]
    return [
        CouplerProxyMappingCfg(
            source=ENTRY_RIGID,
            destination=ENTRY_SOFT,
            bodies=[PRESSABLE_BODIES],
            mode="lagged",
            proxy_relaxation=0.0 if coupling_mode == "one_way" else 1.0,
            collision_pipeline=None,
        )
    ]
