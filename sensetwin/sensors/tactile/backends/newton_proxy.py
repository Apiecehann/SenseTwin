"""Newton's **virtual-proxy coupler**: the pad's rigid-particle contact resolved by a solver both halves sit in.

:mod:`deps.newton_pad` states the coupled manager this framework runs and the one contract it had to subclass — a
hand-rolled loop that steps a rigid solver and a soft one itself and injects the soft contact's reaction into ``body_f``
from a kernel. This module is the **second coupling** ``tasks.cfg.SensorsCfg.pad_coupling`` names: the same scene, the
same sub-step count, the same collision pipeline, with the contact resolved once by a solver that holds both bodies
instead of one force handed across.

**What a coupler buys, and what it does not.** The reaction kernel asks Newton's contact law for the force on the
*particle* and negates it onto the body — one evaluation, on one side. A coupler resolves the pair jointly and harvests
the wrench it applied, so the force on the object is by construction the one the solve used. **That is a property of
where the force is computed, and it is not what carries the object**: measured on Taccel's own pad, this route built
over a *teleported* gel reproduced the coupled law's press and lifted the cube **0.136 mm** of the tool's **150 mm**,
because the contact law reads the particle's step over the sub-step from a snapshot the carry had already written past —
zero, on either route (`docs/04-hardware` §14.7). What carries the object is the gel's rigid motion stated as a
**velocity per sub-step** (:meth:`deps.newton_pad.carry_pads`), which the solver's own predictor advances the particle
by; with it this route lifted the cube **+134.4 mm** of the 150 on that pad, against the coupled route's **+135.1 mm** in
the same measurement. **What the lattice exposed was the contact law both routes hand a particle, and that is fixed.** Over five runs of the
one case on the shipped body the pads read **0.0022 mm** and **14.9492 mm** at the two ends, the close handed over at
**162**, **184** and **188** and once never inside the window, and the object slipped **-9.659 mm** of the 150 or was
carried **+147.035 mm**. The cause was not the coupler: a particle-against-shape coefficient is the **mean** of the two
materials, and the *shape* half was Newton's own rigid-contact default, which on this coat puts the contact at **5.66x**
the gel's own number — and **21.15x** it on the damping (`docs/04-hardware` §14.2). With the gel written onto both halves
the same case reads **0.7623 / 0.7744 mm** and **0.7561 / 0.7668 mm** over two runs, hands over at **162** both times, and
carries the object **+141.556** and **+141.568 mm** of the 150 (`tests/integration/test_tactile_pad.py`,
`docs/04-hardware` §14.7).

**What this module builds.** Newton ships the coupling (``newton.solvers.experimental.coupled``): one model partitioned
into named **entries** with disjoint ownership, with a **directed proxy** routing one entry's entities into another's
solver as virtual bodies. The declaration is:

* **two entries** — the rigid half owns every body, joint and shape, and is solved by the task's own ``SolverMuJoCo``
  block, so the grasp this task measured is the grasp this manager runs; the soft half owns every **particle** and is
  solved by ``SolverVBD``.
* **one directed proxy**, rigid to soft, naming the palm and the two jaws. The destination sees those bodies as
  :attr:`newton.BodyFlags.PROXY` entities — the coupler marks them itself (``solver_coupled.py``) — which is what puts
  the finger **inside** the soft solve: ``SolverVBD`` is a :class:`~newton.solvers.experimental.coupled.CouplingInterface`
  destination, and it harvests the body-particle contact forces it applied to proxy bodies. The contact is therefore
  resolved once, by a solver that has both bodies in it, and the wrench it reports is the one it applied.

**One setting is not a default.** ``integrate_with_external_rigid_solver`` is forced to ``False``. The vendored coupled
manager states ``True``, which tells VBD a rigid solver it does not own is advancing the bodies; under a proxy that
makes the destination skip integrating the proxy body and the press collapses — measured on the shipped pad at the same
closed 2 mm standoff: **0.0465 mm** with ``False`` against **0.0059 mm** with ``True``, where the coupled law's own soft
half reads **0.0465 mm**. **The press is the condition this route has to meet first**: a proxy that carried the object
by breaking the press would be a different scene rather than the same one with a carry in it, and the pair this route
reads on the shipped sheet's own close — **1.9330 / 1.8889 mm** of particle press against the coupled law's
**1.9204 / 1.9380 mm** — is the same press to a percent.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

from sensetwin.sim.backends._upstream import resolve_symbol
from sensetwin.sim.backends.newton_tendon import (
    create_fixed_tendon_control,
)

__all__ = [
    "ENTRY_RIGID",
    "ENTRY_SOFT",
    "FINGER_BODY_NAMES",
    "HAND_BODY_NAME",
    "PROXY_MANAGER_CLASS_NAME",
    "PROXY_MANAGER_CLASS_TYPE",
    "ROBOT_BODY_PREFIX",
    "coupled_module",
    "manager_class",
    "proxy_bodies",
    "proxy_solver",
]

ENTRY_RIGID: str = "rigid"
"""The entry that owns every body, joint and shape, solved by the task's own MuJoCo block [-]. """

ENTRY_SOFT: str = "soft"
"""The entry that owns every particle, solved by VBD, and that receives the proxy bodies [-]. """

HAND_BODY_NAME: str = "panda_hand"
"""The palm, by literal body name — the same body :data:`hardware.sensors.contact.HAND_BODY_EXPR` names [-].

Spelled out rather than imported, and asserted equal by ``tests/deps/test_newton_proxy.py``: this module is imported
on the physics path, and the sensor tier's kind registry is a graph a solver does not need.
"""

FINGER_BODY_NAMES: tuple[str, ...] = ("panda_leftfinger", "panda_rightfinger")
"""The two jaws, by literal body name — the pair :data:`hardware.sensors.contact.FINGER_BODIES` names [-].

A proxy that named only the palm would leave the gel's contact with the jaw that presses it outside the soft solve,
which is the contact a grasp is *made* of.
"""

ROBOT_BODY_PREFIX: str = "panda_"
"""What every link of this task's robot is named [-], and the rule that tells a link from what a pad may press.

A *name*, not a structure: Newton knows which bodies an articulation owns, but the proxy is built while the model is
being partitioned and the coupler's own entries are the articulations. A robot whose links are not ``panda_*`` is a
robot whose proxy list changes, and the name is the same kind of statement every other body-selected term in this
framework makes (``hardware.sensors.contact.FINGER_BODY_EXPR``).
"""

PROXY_MANAGER_CLASS_NAME: str = "NewtonCoupledProxyManager"
"""The name this manager is published under, and the ``class_type`` a task's physics block states [-]."""

PROXY_MANAGER_CLASS_TYPE: str = f"{__name__}:{PROXY_MANAGER_CLASS_NAME}"
"""``module:attribute`` for that name [-], the form every other solver in this stack states its manager in."""

_MANAGER: Any = None
"""The manager class :func:`manager_class` builds, cached [-]; see that function for why it is not a module-level class."""


def coupled_module() -> Any:
    """Returns Newton's coupled-solver module, imported on first use [-].

    A lazy import for the reason the whole ``deps`` seam is lazy: ``newton.solvers.experimental`` resolves its
    submodules on attribute access, and a module imported at this module's own import time is a Newton import every
    ``SensorCfg`` construction would pay.
    """
    return importlib.import_module("newton.solvers.experimental.coupled")


def proxy_bodies(model: Any) -> list[int]:
    """Returns the rows of every world's palm, jaws and free objects in ``model.body_q`` [-].

    **Every world**, because a proxy is a mapping per world and the coupler refuses a source and a destination proxy in
    different ones: this framework builds one Newton world per environment, so a one-environment list would leave every
    other environment's pads unheld. Selected by the **last segment** of the body label, which is the name a task states
    a bind with, for the reason :func:`deps.newton_pad.body_rows` gives.

    **The palm and the jaws are the pad's own attachment; every other non-link body is what a pad can press.** A particle
    solver can only contact geometry that is inside it, and a body's shape reaches the destination view only with its
    body: measured on the sheet's own close, an object whose *shape* was owned by the soft entry but whose *body* was not
    arrived as geometry with no transform, and the pad that met it scattered to **153 mm** on the first contact step.
    So a proxy is one list naming both, and "not a link of the robot" is the rule that puts an object in it.
    """
    wanted = {HAND_BODY_NAME, *FINGER_BODY_NAMES}
    rows: list[int] = []
    for row, label in enumerate(getattr(model, "body_label", None) or []):
        name = str(label).rsplit("/", 1)[-1]
        if name in wanted or not name.startswith(ROBOT_BODY_PREFIX):
            rows.append(int(row))
    return rows


def manager_class() -> Any:
    """Returns the proxy manager, built on first use and **subclassed** for the two seams the base cannot serve.

    The base is ``isaaclab_contrib``'s coupled MJWarp + VBD manager, kept for everything that is not the solve: the
    deformable registry, the builder hooks, the import of the stage, the collision pipeline and ``notify_model_changed``
    on both sub-solvers. What it cannot serve is its own two-solver loop, so this subclass replaces exactly that:

    * :meth:`_build_solver` builds the two entries and the coupler instead of a rigid and a soft solver, and publishes
      the **rigid half** in the canonical ``_solver`` slot. ``NewtonManager._update_sensors`` reports contact forces
      through that slot and the base class puts a placeholder there whose ``update_contacts`` raises, which is a contact
      sensor that cannot be read in a run that carries a pad.
    * :meth:`_step_solver` runs the coupler's own step, which is where the two halves meet.

    And one override that is a *removal*: the base rebuilds the soft solver's BVH from the top-level state each step,
    which was right when the soft solver owned that state and is wrong when the coupler hands it a per-entry view.

    Built here rather than declared at module scope because it subclasses upstream classes and resolves Newton symbols,
    and a config that declares no pad must not pay for a solver.
    """
    global _MANAGER
    if _MANAGER is None:
        base = resolve_symbol("NewtonCoupledMJWarpVBDManager")[0]
        SolverVBD = resolve_symbol("SolverVBD")[0]
        SolverMuJoCo = resolve_symbol("SolverMuJoCo")[0]
        NewtonManager = resolve_symbol("NewtonManager")[0]

        class NewtonCoupledProxyManager(base):  # type: ignore[misc, valid-type]
            """The coupled manager's two entries, coupled by Newton's virtual-proxy coupler.

            The name is load-bearing rather than descriptive: ``InteractiveScene`` dispatches on it
            (``sim.physics_manager.__name__.lower().startswith("newton")``) and refuses anything else as an unsupported
            physics backend, so a subclass of a Newton manager has to be called one.
            """

            _proxy_solver: Any = None
            _proxy_bodies: tuple[int, ...] = ()

            @classmethod
            def _build_solver(cls, model: Any, solver_cfg: Any) -> None:
                """Builds the two entries, the coupler, and the canonical slots the framework reads.

                The sub-solver kwargs are filtered by **signature**, as the base class does it: a task's block is a
                ``@configclass`` carrying fields the manager's own constructor does not take, and the filter is what
                lets one task state both this solver and the one it ships with.
                """
                coupled = coupled_module()
                Entry = coupled.SolverCoupled.Entry
                Proxy = coupled.SolverCoupledProxy.Proxy
                ProxyConfig = coupled.SolverCoupledProxy.Config

                rigid_kwargs = cls._solver_kwargs(SolverMuJoCo, solver_cfg.rigid_solver_cfg)
                soft_kwargs = cls._solver_kwargs(SolverVBD, solver_cfg.soft_solver_cfg)
                # Not a default; see the module docstring for the two measurements.
                soft_kwargs["integrate_with_external_rigid_solver"] = False
                # **The contact list a lattice needs, which the coupled manager sizes and this one did not.** Newton's
                # ``SolverVBD`` allocates one particle-contact list **per rigid body** with a fixed capacity and drops
                # what does not fit, reporting it from inside the kernel where no Python-level counter can see it:
                # measured on a lattice body, a run overflows it (``Per-body particle contact buffer overflowed
                # 262 > 256``, 47,420 times across `tests/integration/test_tactile_pad.py`'s tactile cases) and what the
                # pads then read is not the contact the solve applied. The coupled route has sized the list from the
                # finalized model since this framework shipped a lattice
                # (:func:`deps.newton_pad.particle_contact_buffer`); a capacity that is a property of the *model* has to
                # be stated wherever the model is in hand, and this is the other place it is.
                from sensetwin.sensors.tactile.backends.newton_pad import particle_contact_buffer

                soft_kwargs["rigid_body_particle_contact_buffer_size"] = particle_contact_buffer(model)

                def rigid_entry(view: Any) -> Any:
                    cls._rigid_solver = SolverMuJoCo(view, **rigid_kwargs)
                    return cls._rigid_solver

                def soft_entry(view: Any) -> Any:
                    cls._soft_solver = SolverVBD(view, **soft_kwargs)
                    return cls._soft_solver

                bodies = list(range(int(model.body_count)))
                joints = list(range(int(model.joint_count)))
                particles = list(range(int(model.particle_count)))
                proxies = proxy_bodies(model)
                if not proxies:
                    raise RuntimeError(
                        "a proxy-coupled run names no palm or jaw in the model's own body labels "
                        f"({HAND_BODY_NAME!r}, {FINGER_BODY_NAMES!r}); the proxy is what puts the finger inside the "
                        "soft solve, so a run without one would be the coupled law with its reaction kernel missing"
                    )
                cls._proxy_bodies = tuple(proxies)
                # **Every shape but the proxy bodies' own.** A proxy body brings its geometry into the destination
                # view by itself (``_entry_visible_shapes`` keeps the shapes of the proxy bodies), so owning them here
                # as well would put the same finger in the soft solve twice — once as a virtual body and once as the
                # entry's own geometry — and a pad pressed by both is a pad pressed twice. Measured with them owned:
                # the pads read **0.0240 mm** and **151.31 mm** on the sheet's own close, against **1.7087 / 1.7402 mm**
                # for the coupled law. The world's static shapes and every other body's are in, which is what puts the
                # object and the table inside the solve a pad's particles are integrated in.
                proxy_set = {int(i) for i in proxies}
                shape_body = list(model.shape_body.numpy())
                soft_shapes = [index for index, owner in enumerate(shape_body) if int(owner) not in proxy_set]

                cls._proxy_solver = coupled.SolverCoupledProxy(
                    model=model,
                    entries=[
                        # The rigid entry states **no shapes**, which is not the same as seeing none: a view whose
                        # entry names none keeps every shape of the bodies it owns *and* the world's static ones. That
                        # is the whole rigid half — the robot, the object, the table — and it is why the shapes can be
                        # owned by the soft entry without the rigid solve losing its own collisions.
                        Entry(
                            name=ENTRY_RIGID,
                            solver=rigid_entry,
                            bodies=bodies,
                            joints=joints,
                        ),
                        Entry(
                            name=ENTRY_SOFT,
                            solver=soft_entry,
                            particles=particles,
                            shapes=soft_shapes,
                        ),
                    ],
                    coupling=ProxyConfig(
                        proxies=[
                            Proxy(
                                source=ENTRY_RIGID,
                                destination=ENTRY_SOFT,
                                bodies=proxies,
                                mode="lagged",
                                proxy_relaxation=1.0,
                            )
                        ]
                    ),
                )

                NewtonManager._solver = cls._rigid_solver
                NewtonManager._use_single_state = False
                NewtonManager._needs_collision_pipeline = True
                # **The carry this route needs, and the reason the coupler is not enough on its own.** A teleported pad
                # has no step over the sub-step the contact law reads, so a contact resolved *inside* the particle solve
                # still sees no slip; a velocity is not hidden, because the solver's own predictor advances the particle
                # and the snapshot predates the advance. So this manager declares that its pads are carried from the
                # sub-step seam (`deps.newton_pad.carry_pads`, called from :meth:`_step_solver`) rather than from the
                # post-actuator one, and `deps.newton_pad.follow_pads` seats and nothing else.
                NewtonManager._pads_carry_per_substep = True

            @classmethod
            def _solver_kwargs(cls, solver: Any, block: Any) -> dict[str, Any]:
                """Returns the fields of a task's solver block that ``solver``'s own constructor takes [-].

                ``block`` may be ``None`` — a task that states no rigid block is a task whose rigid half is the
                solver's own defaults — and a field the constructor does not name is the block's statement about the
                *other* solver, which is what the coupled config carries both of.
                """
                valid = set(inspect.signature(solver.__init__).parameters) - {"self", "model"}
                values = {} if block is None else dict(block.to_dict())
                return {name: value for name, value in values.items() if name in valid}

            @classmethod
            def _step_solver(
                cls, state_in: Any, state_out: Any, control: Any, contacts: Any, substep_dt: float
            ) -> None:
                """Carries the pads for this sub-step, then runs the coupler's step.

                The frame's own collision detection has already run (``_simulate_full``/``_simulate_physics_only``
                collide before the sub-steps), so this is the buffer the coupled solve consumes — and the coupler
                distributes it to the entries itself rather than each half running its own detector.

                The carry comes **first** and is why this override exists: the coupler's own ``step`` begins by
                distributing ``state_in`` into each entry's view, so a velocity written here is the velocity the soft
                entry's ``forward_step`` predicts from, and a pin written here is the position it snapshots as the
                particle's previous one. Written after the distribution instead, both would be a sub-step late.
                """
                from sensetwin.sensors.tactile.backends.newton_pad import carry_pads

                carry_pads(state_in, substep_dt)
                cls._proxy_solver.step(
                    state_in,
                    state_out,
                    control,
                    contacts if contacts is not None else cls._contacts,
                    substep_dt,
                )

            @classmethod
            def create_fixed_tendon_control(cls, articulation: Any) -> Any:
                """Drive tendons through the proxy manager's MJWarp entry."""
                return create_fixed_tendon_control(cls, articulation)

            @classmethod
            def _simulate_physics_only(cls) -> None:
                """The base's step, without its per-step soft BVH rebuild.

                ``NewtonCoupledMJWarpVBDManager._simulate_physics_only`` rebuilds ``cls._soft_solver``'s BVH from
                ``cls._state_0``. That is right when the soft solver owns that state, and wrong here: the coupler builds
                its soft solver against a per-entry **view**, so the top-level state is not the state it indexes.
                """
                NewtonManager._simulate_physics_only.__func__(cls)

        _MANAGER = NewtonCoupledProxyManager
        globals()[PROXY_MANAGER_CLASS_NAME] = _MANAGER
    return _MANAGER


def proxy_solver(
    physics: Any,
    *,
    iterations: int = 10,
    coupling_mode: str = "two_way",
) -> Any:
    """Returns a task's physics block with the **proxy** manager, everything else as it was [-].

    The statement a proxy-coupled run makes, as a function rather than as a second copy of a config: the entries take
    the task's own ``MJWarpSolverCfg`` and sub-step count, so the grasp this task measured is the grasp this variant
    runs, and only the coupling between the two halves changes.

    Args:
        physics: The task's :class:`~isaaclab_newton.physics.NewtonCfg`.
        iterations: VBD iterations per sub-step [-] — the same number and the same meaning as
            :func:`deps.newton_pad.soft_body_solver`'s.
        coupling_mode: ``"two_way"`` or ``"one_way"`` [-]. Carried on the config the manager reads; the coupler itself
            is directional by construction and this is the name the framework's own readers dispatch on.

    Returns:
        A new ``NewtonCfg`` whose ``class_type`` is this manager's.
    """
    manager_class()
    NewtonCfg = resolve_symbol("NewtonCfg")[0]
    CoupledMJWarpVBDSolverCfg = resolve_symbol("CoupledMJWarpVBDSolverCfg")[0]
    VBDSolverCfg = resolve_symbol("VBDSolverCfg")[0]
    collision = physics.collision_cfg
    if collision is not None and hasattr(collision, "soft_contact_margin"):
        from dataclasses import replace

        from sensetwin.sensors.tactile.backends.newton_pad import PAD_SOFT_CONTACT_MARGIN

        collision = replace(collision, soft_contact_margin=PAD_SOFT_CONTACT_MARGIN)
    return NewtonCfg(
        num_substeps=physics.num_substeps,
        debug_mode=physics.debug_mode,
        use_cuda_graph=physics.use_cuda_graph,
        solver_cfg=CoupledMJWarpVBDSolverCfg(
            class_type=PROXY_MANAGER_CLASS_TYPE,
            rigid_solver_cfg=physics.solver_cfg,
            soft_solver_cfg=VBDSolverCfg(
                iterations=int(iterations),
                particle_enable_self_contact=False,
            ),
            coupling_mode=str(coupling_mode),
        ),
        collision_cfg=collision,
        default_shape_cfg=physics.default_shape_cfg,
    )
