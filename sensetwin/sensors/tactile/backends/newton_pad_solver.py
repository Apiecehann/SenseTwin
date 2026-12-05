"""The solver a pad needs: the coupling names a run states, the counts its gel converges at, and the managers.

The half of :mod:`deps.newton_pad` that is about the *model* rather than about a builder or a step: the coupled
manager subclass that sizes the pad's contact buffer, the two couplings a run chooses between, and the config a
task's physics block becomes. Kept apart because a config that declares no pad must not pay for a solver.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sim.backends.newton_tendon import (
    create_fixed_tendon_control,
)


PAD_COUPLING_COUPLED: str = "coupled"
"""The coupling name for the hand-rolled two-solver loop the vendored manager ships [-]; see :func:`soft_body_solver`.

The route a run states to put Newton's reaction kernel in its graph. That kernel recomputes the body's force from
``model.soft_contact_ke``/``soft_contact_kd`` rather than from the **pair's** average the particle's own force is built
from, so this route's two halves are not equal and opposite (`docs/04-hardware` §14.7 counts the launches that separate
them). A run wants it when that kernel is what it means to measure, which is why it stays a name rather than becoming
unreachable.
"""

PAD_COUPLING_PROXY: str = "proxy"
"""The coupling name for Newton's virtual-proxy coupler [-]; see :mod:`deps.newton_proxy` and `docs/04-hardware` §14.7.

**What a padded run gets when it states nothing.** The proxy route resolves the particle-against-rigid contact once, by a
solver holding both bodies, and harvests the wrench it applied — so the force on the object is the one the solve used and
there is no second evaluation to be unequal to. It is the default because a shifted default is the only honest way to
stop paying for the other one's split, and it is a *field* rather than a rewritten caller, so a study that wants the
coupled route states one word (:data:`tasks.cfg.SensorsCfg.pad_coupling`).
"""

PAD_COUPLINGS: tuple[str, ...] = (PAD_COUPLING_PROXY, PAD_COUPLING_COUPLED)
"""Every coupling a run may state, **the default first**, in the order a config listing them should state them [-].

A name rather than a branch in a caller, so a third coupling is a registry entry and a document section rather than an
edit to :func:`tasks.cfg.SensorsCfg.pad_entries`' call site. The order is load-bearing rather than cosmetic —
``PAD_COUPLINGS[0]`` is what :func:`pad_solver` and :class:`tasks.cfg.SensorsCfg` both default to, and
``tests/deps/test_newton_proxy.py`` asserts the three agree instead of leaving a reader to infer it from two files.
"""


VBD_ITERATIONS: int = 20
"""Vertex Block Descent iterations per sub-step [-]: **the count the shipped pad's own elasticity converges at**.

An iteration count is a property of the *body* and not of the solver, and this is the measurement that says so. VBD is a
block descent, so the same volume cut more finely needs more sweeps before the elastic response reaches its fixed point —
and a body that has not reached it is not a softer gel, it is a *different* one, because the number this tier states is
a material (:data:`sensetwin.sensors.gel.GEL_YOUNG`). Measured on one pad with its glued face pinned, its tet damping at
**1 Pa s** and **10.5 N** of tangential load spread over its coat — six times the **1.6-1.7 N** the shipped grasp asks of
a pad, a load whose own line `tests/hardware/test_gel_shear.py` measures — the coat's shear reads, in mm:

| mesh | 10 iters | 20 | 40 | 60 | 120 |
|---|---|---|---|---|---|
| 98 particles (Taccel's own) | 0.1616 | 0.1602 | 0.1602 | 0.1602 | 0.1602 |
| 588 (13 cells) | 0.1692 | 0.1224 | 0.1214 | 0.1214 | 0.1214 |
| 3,920 (27 cells, the body this replaced) | **1.1138** | 0.3949 | 0.1518 | 0.1224 | 0.1178 |
| **675 (14 cells, shipped)** | 0.1974 | **0.1226** | 0.1201 | 0.1201 | 0.1201 |

Each row is the same pad at another count — Taccel's own mesh through :func:`sensetwin.sensors.pad.read_pad`, and
:func:`sensetwin.sensors.pad.lattice_pad` with a :class:`sensetwin.sensors.pad.LatticeSpec` of **13** cells and ``(1, 1)``
layers, **27** and ``(2, 2)``, and the shipped **14** and ``(1, 1)`` — so the sweep is one pad at four resolutions and a
reader repeats it by stating another. The shipped row is the one `tests/hardware/test_gel_shear.py` measures; the other three
are the sweep that chose it.

**That 1 Pa s is load-bearing, because a table of an elastic fixed point has to say when it was read.** At it, 300
sub-steps of 1/2400 s is the elastic equilibrium — the same reading comes back at 600 — where at the **1.7857e4 Pa s** the
material ships the same window is **1.25** relaxation times and reads **half** of the settled **0.1201 mm** above, at
**0.0567 mm**, with the ten-sweep counterfactual flowing to **1.4956 mm** instead of reading a soft gel. So the count is
stated against the elasticity and not against the shipped viscosity, and `tests/hardware/test_gel_shear.py` reads both to say so.

``VBDSolverCfg``'s own default of ten is right for the 98-particle mesh this tier started with — **0.9 %** off its own
fixed point — and **9.5x** wrong for the 27-cell one (**1.1138 mm** against the **0.1178 mm** it converges to at 120
sweeps, and **0.1224** at the sixty it needs), which is what a body does with a count that is not its own: at the
**material's own** viscosity the standalone window leaves **86 of the shipped body's 1,960 tets inverted** at ten and
**none** at the tier's twenty, against the 27-cell body's **3,353** and **1,034** — one mesh still flowing where the other
has settled. On the play cycle the same difference shows as a body rather than a number: at the **29.76 Pa s** a carrying
sheet states the 27-cell lattice completes the shipped close and lift with **none of its 14,580 tets inverted** — and at
the material's own it does not, which is what the paragraph below measures.

**And the *step* is the other half of that count, which is what a run pays for it.** VBD writes the damping into its
Hessian as a penalty of stiffness ``k_damp / dt``, and a play cycle integrates at ``sim.dt`` 1/600 s over
``num_substeps`` 10 — **1/6000 s**, five times finer than the **1/1200 s** the rigs above are read at. Measured on the
anchored glue a scene's pads get, over the same 9.25 mm carry and the same held window, the shipped body settles at the
tier's count at that step — **11.4 um** from a frame it is glued to — where the finer body **multiplies**: **8.7 mm**
thirty sub-steps past the stop and **27.6 m** by the end of the quarter-second, a coat outside the representable range
and the NaN a padded play cycle dies of. The **same** count settles that body to the shipped one's own order once it is
**60** (**12.0 um**), and at the rigs' own 1/1200 s step the tier's count merely fails to settle it (**76.5 um**). So
twenty is the *shipped* body's count **at the step a run integrates at**, and stating it for a finer body costs the run
rather than the reading —
`tests/hardware/test_gel_coast.py::test_a_coast_at_the_play_cycles_own_sub_step_is_the_counts_of_one_body_and_not_the_others`
is that measurement, on both bodies and both steps.

Twenty is the smallest count the shipped body is converged at — its shear reads
**0.1226 mm** there against **0.1201 mm** at 40, where the 27-cell body needs **60** — and it is checked rather than
asserted: `tests/hardware/test_gel_shear.py` measures the same curve on **both** bodies and fails if the tier's count is not on
the shipped one's plateau.

**And the count is not where this tier's cost is.** One sub-step costs **1.38 ms** at one iteration and **19.1 ms** at
twenty, i.e. the cost is per iteration and not per particle — but over the whole 230-step play cycle, which is a rigid
solve, a collision pipeline, the reads and the ray casts as well, the shipped body at twenty iterations runs in
**189.3 s** against the 27-cell body's **191.0 s** at ten. So the change that made the gel the material it states is
cost-neutral, and a study that has to be cheaper still has the resolution to trade rather than this number.
"""


PAD_SOFT_CONTACT_MARGIN: float = 2.5e-4
"""How far outside its radius a gel particle starts feeling a rigid shape [m].

**The pipeline's own 10 mm is the one number a pad cannot inherit**, and it is not a refinement: Newton's
``CollisionPipeline`` defaults ``soft_contact_margin`` to 0.01, so a particle begins contacting a shape 10 mm from its
centre, while a pad's mounting face is glued a millimetre from the finger it is glued to. Measured: with the default the
pad's own finger is inside every stick particle's contact reach, the first sub-step pushes them out by centimetres and
the run is NaN before its first control step is over. A gel is 5.93 mm thick, so *nothing* about a pad is a centimetre-scale
quantity.

A quarter of a millimetre rather than zero, because a contact that only begins on overlap is a contact that is already
penetrating when it starts: this is a quarter of the **0.5 mm** particle radius
(:data:`sensetwin.sensors.gel.GEL_PARTICLE_RADIUS`), which leaves the reach ``radius + margin`` = 0.75 mm inside the
1 mm a shipped pad stands off its finger.
"""


SOLVER_PARTICLE_CONTACT_LIST: int = 256
"""``SolverVBD``'s own per-body particle-contact list [-], which :func:`particle_contact_buffer` raises and never lowers.

The solver allocates one list *per rigid body* of this many entries and reports what did not fit: measured on the
shipped lattice gel, a flat **16 mm** indenter pushed 2 mm into it overflows the default with **2,712-2,928** contacts on
that one body, i.e. the list is eleven times over capacity (`tools/diag_tactile.py`). The press that comes out is the
same either way — **0.3231 mm** to four digits at 256 and at 3,920 — so what the default drops is not what holds the gel
up, and an overflowing list is an *unstated* behaviour rather than a wrong number here.
"""


def particle_contact_buffer(model: Any) -> int:
    """Returns the per-body particle-contact list a **finalized** model needs [-].

    **A gel's contact count is a function of its own resolution, and the solver's default is sized for a coarse one.**
    ``SolverVBD``'s ``rigid_body_particle_contact_buffer_size`` is a *fixed* capacity per rigid body, documented as never
    grown at run time, and the solver says so out loud when it is exceeded ("Per-body particle contact buffer overflowed
    2712 > 256"). The capacity a gel needs is the number of its particles a body can touch, and at this tier's
    resolution that is most of them: a **60 mm** cube covers both **40 mm** pads at once, and the smallest press this
    tier measures — one flat indenter on one pinned pad — already reaches **2,928** contacts
    (``tools/diag_tactile.py``).

    The cap is therefore the model's own particle count, which is the most one body can reach without being told how many
    pads share its world: a body only meets the particles of its own world, so any larger number is a per-world factor of
    wasted allocation and any smaller one is a contact that disappears.

    Args:
        model: A finalized Newton model.

    Returns:
        The capacity [-], at least :data:`SOLVER_PARTICLE_CONTACT_LIST`.
    """
    return max(SOLVER_PARTICLE_CONTACT_LIST, int(getattr(model, "particle_count", 0) or 0))

_MANAGER: Any = None
"""The manager class :func:`manager_class` builds, cached [-]; see that function for why it is not a module-level class."""

MANAGER_CLASS_NAME: str = "NewtonCoupledMJWarpVBDContactsManager"
"""The name the manager is published under, and the ``class_type`` a task's physics block states [-].

A string rather than the class object, for the reason :func:`manager_class` gives.
"""

MANAGER_CLASS_TYPE: str = f"{__name__}:{MANAGER_CLASS_NAME}"
"""``module:attribute`` for that name [-], which is the form every other solver in this stack states its manager in."""


def manager_class() -> Any:
    """Returns the coupled manager this framework runs, built on first use and **subclassed** for two reasons.

    ``isaaclab_contrib``'s coupled manager steps its rigid sub-solver with ``contacts=None``
    (``coupled_mjwarp_vbd_manager.py``, ``_rigid_step``). That is a contract rather than an oversight: a sub-solver that
    runs its own collision detection — ``use_mujoco_contacts=True``, the flag ``MJWarpSolverCfg`` defaults to — ignores
    the argument, so ``None`` is exactly right for it. A sub-solver told to read **Newton's** contact buffer instead
    (``use_mujoco_contacts=False``) dereferences it and raises ``'NoneType' object has no attribute
    'rigid_contact_max'`` on the first sub-step, which is a run that builds a scene, adds its pads and then dies inside
    the solver.

    This framework's MJWarp block is the second kind on purpose: ``tasks.cfg``'s physics carries the hydroelastic contact
    model, its ``njmax``/``nconmax`` are sized for that model's contact count, and every grasp number this task has was
    measured through Newton's pipeline. So the subclass hands the rigid sub-solver **the buffer the pipeline just
    filled** rather than switching the contact model — four lines, and the pad's task keeps the physics it was measured
    with.

    **The second reason is the build.** ``coupled_mjwarp_vbd_manager._build_solver`` refuses that same block twice: once
    because its rigid half is told to read Newton's contacts (``use_mujoco_contacts=False``), and once when
    ``NewtonManager._report_contacts`` is set, because its canonical ``_solver`` slot holds a bare ``SolverBase`` whose
    ``update_contacts`` raises. Both refusals describe the base class's own slots, which this subclass replaces: the
    build is its own (:meth:`_build_solver`, :meth:`_build_pair`), so the pad's task keeps the contact model *and* the
    shared task block's contact sensors.

    Built here rather than declared at module scope because it subclasses an upstream class, and this module is imported
    by every ``SensorCfg`` construction (through the kind registry): a class is cheap and the import behind it is not, so
    a config that declares no pad must not pay for a solver.
    """
    global _MANAGER
    if _MANAGER is None:
        base = resolve_symbol("NewtonCoupledMJWarpVBDManager")[0]

        # The name is load-bearing rather than descriptive: ``InteractiveScene`` dispatches on it
        # (``sim.physics_manager.__name__.lower().startswith("newton")``) and refuses anything else as an unsupported
        # physics backend, so a subclass of a Newton manager has to be called one.
        class NewtonCoupledMJWarpVBDContactsManager(base):  # type: ignore[misc, valid-type]
            """The coupled MJWarp + VBD manager, with the contacts Newton's pipeline already computed.

            Five overrides, and four of them are seams rather than behaviour. Two are the same seam seen twice: the base
            class fills the canonical ``_solver`` slot with a placeholder and then hands that placeholder's own ``None``
            contacts to a rigid sub-solver that reads them. This framework's tasks use both — a task that senses a grasp,
            and a solver that reads Newton's contact buffer — so the slot holds the solver that can answer instead of the
            one that cannot, and the build that installs it is this subclass's own (:meth:`_build_solver`,
            :meth:`_build_pair`). The third is the **carry** (:meth:`_step_solver`): the gel's rigid motion is the
            frame's velocity over one sub-step rather than a teleport per physics step, which is the difference between a
            contact that can see the pad slide and one that cannot (see the module docstring). The fourth is the size of
            the contact list a gel needs (:func:`particle_contact_buffer`), which is a function of the *model* and so
            cannot be stated on a config. The fifth is that this build keeps contact **reporting**: the shared task block
            declares two contact sensors, they are created before this build runs and set ``_report_contacts``, so
            inheriting the base's refusal would refuse every coupled task.
            """

            @classmethod
            def _build_solver(cls, model: Any, solver_cfg: Any) -> None:
                """Builds the pair this framework runs, then publishes the slots its step and sensors read.

                The particle-contact list is written onto the *soft* config here, before the pair is built, because
                this is the one place the finalized model is in hand: an upstream ``VBDSolverCfg`` states what a gel is,
                and how many contacts it makes is a property of the model it was added to
                (:func:`particle_contact_buffer`).

                The canonical ``_solver`` is the rigid half rather than a placeholder, because
                ``NewtonManager._update_sensors`` reports contact forces through it. Nothing steps through that slot:
                the coupled manager's own ``_step_solver`` runs the two sub-solvers explicitly.
                """
                soft = getattr(solver_cfg, "soft_solver_cfg", None)
                if soft is not None:
                    # Not a declared field of the upstream config, and read anyway: the coupled manager builds its soft
                    # half from `soft_solver_cfg.to_dict()` filtered to `SolverVBD.__init__`'s own parameters, and this
                    # is one of them — so an attribute set here arrives there and nowhere else needs to know.
                    soft.rigid_body_particle_contact_buffer_size = (
                        particle_contact_buffer(model))
                cls._build_pair(model, solver_cfg)
                import warp as wp

                NewtonManager = resolve_symbol("NewtonManager")[0]
                # The carry this coupling needs, stated on the manager rather than inferred by the hook that reads it:
                # the pad is carried from the sub-step seam below rather than from the post-actuator one, because a
                # teleported pad has no step over the sub-step this loop's contact law reads (see the module docstring).
                NewtonManager._pads_carry_per_substep = True  # noqa: SLF001 - read back by :func:`follow_pads`
                import numpy as np

                from sensetwin.sensors.tactile.backends.newton_pad import pads as registered_pads

                n_particles = int(getattr(model, "particle_count", 0) or 0)
                soft_pf = (
                    wp.zeros(n_particles, dtype=wp.vec3, device=model.device) if n_particles > 0 else None
                )
                if n_particles > 0:
                    owner_np = np.full(n_particles, -1, dtype=np.int32)
                    for group in registered_pads().values():
                        for pad in group:
                            if pad.follows and pad.body_row >= 0 and pad.offset + pad.count <= n_particles:
                                owner_np[pad.offset : pad.offset + pad.count] = int(pad.body_row)
                    owner_body = wp.array(owner_np, dtype=wp.int32, device=model.device)
                else:
                    owner_body = None
                cls._soft_particle_f = soft_pf  # noqa: SLF001 - exact per-particle world contact force [N]
                NewtonManager._soft_particle_f = soft_pf  # noqa: SLF001
                cls._soft_particle_owner_body = owner_body  # noqa: SLF001 - owning jaw body row per pad particle
                NewtonManager._soft_particle_owner_body = owner_body  # noqa: SLF001

            @classmethod
            def _build_pair(cls, model: Any, solver_cfg: Any) -> None:
                """Builds the two sub-solvers and the slots the coupled loop and its sensors read.

                The same pair the base class builds, without its two refusals: a rigid half that reads **Newton's**
                contact buffer (``use_mujoco_contacts=False``), and a run that reports contacts. Both refusals
                describe the base class's own ``_rigid_step``, which hands that half ``None``, and its own ``_solver``
                slot, which holds a placeholder whose ``update_contacts`` raises. This manager overrides both, so
                neither statement is true of it — and the second one has to go: the shared task block's two contact
                sensors are created before this build and set ``_report_contacts``, so inheriting the refusal would
                refuse every coupled task that declares them.
                """
                if solver_cfg.coupling_mode not in ("one_way", "two_way"):
                    raise ValueError(
                        "coupling_mode must be 'one_way' or 'two_way'.")
                soft_cfg = solver_cfg.soft_solver_cfg
                if not soft_cfg.integrate_with_external_rigid_solver:
                    raise ValueError(
                        "The custom coupling manager requires VBD external "
                        "rigid-body integration.")
                cls._coupling_mode = solver_cfg.coupling_mode
                rigid_cfg = solver_cfg.rigid_solver_cfg
                cls._rigid_solver = rigid_cfg.class_type._create_solver(
                    model, rigid_cfg)
                cls._soft_solver = soft_cfg.class_type._create_solver(
                    model, soft_cfg)
                NewtonManager = resolve_symbol("NewtonManager")[0]
                NewtonManager._solver = cls._rigid_solver  # noqa: SLF001
                NewtonManager._use_single_state = False
                NewtonManager._needs_collision_pipeline = True
                NewtonManager._supports_rigid_body_force_input = True
                # The rigid half implements ``update_contacts``, so a sensor created for a later run — or after a
                # hard reset re-dispatches ``PHYSICS_READY`` — reads the forces MuJoCo solved for the contacts
                # Newton's pipeline generated. Not a relaxation: it is the capability this slot exists for.
                NewtonManager._supports_contact_sensors = True  # noqa: SLF001

            @classmethod
            def _step_solver(
                cls, state_in: Any, state_out: Any, control: Any, contacts: Any, substep_dt: float
            ) -> None:
                """Carries the pads for this sub-step, then runs the coupled loop.

                The carry comes **first**, and before the loop touches the state: :func:`carry_pads` writes the frame's
                velocity over this sub-step into ``state_in.particle_qd`` and pins the glued face in
                ``state_in.particle_q``, and the loop's own ``_step_two_way`` reads both from that state — the reactions
                it injects are computed from ``state_in.particle_qd`` and VBD's own ``forward_step`` snapshots
                ``state_in.particle_q`` as the particle's previous position. Written after the loop instead, both would
                be a sub-step late.
                """
                from sensetwin.sensors.tactile.backends.newton_pad import carry_pads

                carry_pads(state_in, substep_dt)
                super()._step_solver(state_in, state_out, control, contacts, substep_dt)

            @classmethod
            def _rigid_step(cls, state_in: Any, state_out: Any, control: Any, dt: float) -> None:
                """Advances the rigid bodies with the sub-solver this task configured, contacts and all.

                ``particle_count`` is zeroed for the call exactly as the base class does it: the rigid sub-solver has no
                particle dynamics of its own, and leaving the count set makes it integrate a gel it cannot see.
                """
                model = cls.get_model()
                saved = model.particle_count
                model.particle_count = 0
                try:
                    cls._rigid_solver.step(state_in, state_out, control, cls._contacts, dt)
                finally:
                    model.particle_count = saved

            @classmethod
            def create_fixed_tendon_control(cls, articulation: Any) -> Any:
                """Drive tendons through the coupled manager's MJWarp half."""
                return create_fixed_tendon_control(cls, articulation)

            @classmethod
            def _apply_reactions(cls, state: Any, state_prev: Any, dt: float) -> None:
                """Injects the soft-contact reactions into ``body_f``, with the argument the declared Newton added.

                The last of the four overrides, and the same seam as the solver slot's: the base class launches a kernel
                that calls Newton's contact law with the arguments Newton used to take. The declared Newton added a per-shape
                margin, the vendored kernel was never updated for it, and a Warp kernel whose call does not match is a
                code-generation failure rather than a warning — so this framework launches its own copy of the kernel,
                which is the vendored one with that one argument handed on (``deps/newton_reaction.py``).
                """
                from sensetwin.sim.backends.newton_reaction import launch

                launch(cls, state, state_prev, dt)

        _MANAGER = NewtonCoupledMJWarpVBDContactsManager
        # Published under its own name so a **string** can resolve it. A task's physics block states its solver class as
        # a string (`"{DIR}.mjwarp_manager:NewtonMJWarpManager"`), and this one has to be a string too: a
        # ``@configclass`` walks the object graph of what it is handed, and a *class* whose attributes are a live
        # ``SolverMuJoCo``, a ``Model`` and a ``State`` — which this one's are, after the first simulation — is a graph
        # ``configclass._validate`` recurses through until the stack runs out. Measured: the *second* environment in one
        # process died there with a ``RecursionError``.
        globals()[MANAGER_CLASS_NAME] = _MANAGER
    return _MANAGER


def soft_body_solver(
    physics: Any,
    *,
    iterations: int = VBD_ITERATIONS,
    coupling_mode: str = "two_way",
) -> Any:
    """Returns a task's physics block with a solver that integrates particles, everything else as it was.

    The statement a run with a pad makes, as a function rather than as a second copy of a config: the *rigid* half is the
    task's own ``MJWarpSolverCfg`` — the same solver object, so the grasp this task measured is the grasp this variant
    runs — and the soft half is VBD, with the collision pipeline and the sub-step count carried over unchanged.

    **Not the route :func:`pad_solver` picks when a run states none** — that is :data:`PAD_COUPLING_PROXY` — and reachable
    because it is the route that puts Newton's reaction kernel in the graph, which is a thing to measure rather than a
    thing to lose.

    Two-way coupling rather than the config's default one-way, and the reason is what a pad is *for*: a one-way solve
    lets the finger press the gel and the gel say nothing back, so a grasp would be measured against a compliant contact
    that no longer exists. The cost is that the rigid solver now reads contact reactions, which is the point.

    Args:
        physics: The task's :class:`~isaaclab_newton.physics.NewtonCfg`.
        iterations: VBD iterations per sub-step [-]; see :data:`VBD_ITERATIONS`.
        coupling_mode: ``"two_way"`` or ``"one_way"``; see
            :class:`isaaclab_contrib.custom_coupling.CoupledMJWarpVBDSolverCfg`.

    Returns:
        A new ``NewtonCfg`` whose ``class_type`` is the coupled manager's, so nothing else in the framework has to know
        which solver a run chose.
    """
    manager_class()
    NewtonCfg = resolve_symbol("NewtonCfg")[0]
    CoupledMJWarpVBDSolverCfg = resolve_symbol("CoupledMJWarpVBDSolverCfg")[0]
    VBDSolverCfg = resolve_symbol("VBDSolverCfg")[0]
    if type(getattr(physics, "solver_cfg", None)).__name__ == "CoupledMJWarpVBDSolverCfg":
        # Already stated. Idempotent because two callers make this statement — a task variant that names the coupled
        # solver and any config that derives it from its own sensor block — and wrapping a wrapped block would make the
        # *coupled* config the rigid sub-solver.
        return physics
    collision = physics.collision_cfg
    if collision is not None and hasattr(collision, "soft_contact_margin"):
        # Rebuilt rather than set in place: the config is a ``@configclass`` and may be a nested default another config
        # also holds, and `replace` runs the class's own ``__post_init__`` on the new block.
        collision = replace(collision, soft_contact_margin=PAD_SOFT_CONTACT_MARGIN)
    return NewtonCfg(
        num_substeps=physics.num_substeps,
        debug_mode=physics.debug_mode,
        use_cuda_graph=physics.use_cuda_graph,
        solver_cfg=CoupledMJWarpVBDSolverCfg(
            class_type=MANAGER_CLASS_TYPE,
            rigid_solver_cfg=physics.solver_cfg,
            soft_solver_cfg=VBDSolverCfg(
                iterations=int(iterations),
                integrate_with_external_rigid_solver=True,
                particle_enable_self_contact=False,
            ),
            coupling_mode=str(coupling_mode),
        ),
        collision_cfg=collision,
        default_shape_cfg=physics.default_shape_cfg,
    )


def pad_solver(
    physics: Any,
    *,
    coupling: str = PAD_COUPLING_PROXY,
    iterations: int = VBD_ITERATIONS,
    coupling_mode: str = "two_way",
) -> Any:
    """Returns a task's physics block with the solver a stated **coupling** names, everything else as it was.

    The one statement a run makes about how a pad meets the rigid solve, dispatched **by name** so that a third coupling
    is an entry in :data:`PAD_COUPLINGS` rather than a branch in a caller. Both halves it can name take the task's own
    ``MJWarpSolverCfg``, sub-step count and collision pipeline, so the grasp a task measured is the grasp this run makes
    whichever one it states — what changes is where the particle-against-rigid contact is resolved.

    **The default is the proxy**, so a task, a tool and a sheet that declare a pad and say nothing else all run the
    route whose body force is the one its own solve applied; :data:`PAD_COUPLING_COUPLED` is what a study states to put
    the reaction kernel back in the graph (`docs/04-hardware` §14.7).

    Args:
        physics: The task's :class:`~isaaclab_newton.physics.NewtonCfg`.
        coupling: One of :data:`PAD_COUPLINGS`; :data:`PAD_COUPLING_PROXY` when a caller states none.
        iterations: VBD iterations per sub-step [-].
        coupling_mode: ``"two_way"`` or ``"one_way"`` [-].

    Returns:
        A new ``NewtonCfg`` naming the manager that coupling is built on.

    Raises:
        ValueError: If the coupling is not one :data:`PAD_COUPLINGS` names, with the ones it does rather than a
            ``KeyError``: this is read from a config, and a config error should name the field it came from.
    """
    if coupling == PAD_COUPLING_COUPLED:
        return soft_body_solver(physics, iterations=iterations, coupling_mode=coupling_mode)
    if coupling == PAD_COUPLING_PROXY:
        from sensetwin.sensors.tactile.backends.newton_proxy import proxy_solver

        return proxy_solver(physics, iterations=iterations, coupling_mode=coupling_mode)
    raise ValueError(
        f"{coupling!r} is not a pad coupling this framework carries; it carries {', '.join(PAD_COUPLINGS)} "
        f"(`docs/04-hardware` §14.7 is what separates them)"
    )
