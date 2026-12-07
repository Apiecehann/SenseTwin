"""The solver a pad needs: the coupling names a run states, the counts its gel converges at, and the two routes.

The half of :mod:`deps.newton_pad` that is about the *model* rather than about a builder or a step: the proxy and ADMM
route configs a task chooses between, the VBD iteration count its gel converges at, and the collision margin a pad
cannot inherit. The manager itself is :mod:`newton_pad_coupler`. Kept apart because a config that declares no pad must
not pay for a solver.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sensors.tactile.backends.newton_coupler import (
    vbd_particle_contact_buffer,
)
from sensetwin.sensors.tactile.backends.newton_pad_coupler import (
    MANAGER_CLASS_NAME,
    MANAGER_CLASS_TYPE,
    _pad_entries,
    _pad_proxies,
    manager_class,
)



PAD_COUPLING_COUPLED: str = "coupled"
"""The coupling name for Newton's linearized-ADMM coupling [-]; see :func:`pad_solver` and :func:`soft_body_solver`.

The route a run states when it wants a **two-way** solve without a proxy body between the pad and the object. Newton's
``SolverCoupledADMM`` couples the two entries through model-derived constraints: rigid-particle contacts discovered from
shape ownership, plus any cross-entry joints and attachments. It replaced the vendored custom manager's hand-rolled
loop, whose two halves were not equal and opposite because it recomputed the body's force from the model's scalar contact
law rather than from the pair's own average. The name is kept because it is the word a sheet already states; the
algorithm behind it changed, and so did every number measured through it.
"""

PAD_COUPLING_PROXY: str = "proxy"
"""The coupling name for Newton's virtual-proxy coupler [-]; see :func:`pad_solver` and :mod:`deps.newton_coupler`.

**What a padded run gets when it states nothing.** The proxy route resolves the particle-against-rigid contact once, by a
solver holding both bodies, and harvests the wrench it applied — so the force on the object is the one the solve used and
there is no second evaluation to be unequal to. It is the default because a shifted default is the only honest way to
stop paying for the other one's split, and it is a *field* rather than a rewritten caller, so a study that wants the
ADMM route states one word (:data:`tasks.cfg.SensorsCfg.pad_coupling`).
"""

PAD_COUPLINGS: tuple[str, ...] = (PAD_COUPLING_PROXY, PAD_COUPLING_COUPLED)
"""Every coupling a run may state, **the default first**, in the order a config listing them should state them [-].

A name rather than a branch in a caller, so a third coupling is a registry entry and a document section rather than an
edit to :func:`tasks.cfg.SensorsCfg.pad_entries`' call site. The order is load-bearing rather than cosmetic —
``PAD_COUPLINGS[0]`` is what :func:`pad_solver` and :class:`tasks.cfg.SensorsCfg` both default to, and the pad tests
assert the three agree instead of leaving a reader to infer it from two files.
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

    The measured reason the capacity is the model's own particle count, and the presses it was read on, are stated once
    in :func:`sensetwin.sensors.tactile.backends.newton_coupler.vbd_particle_contact_buffer`.

    Args:
        model: A finalized Newton model.

    Returns:
        The capacity [-], at least :data:`SOLVER_PARTICLE_CONTACT_LIST`.
    """
    return vbd_particle_contact_buffer(model, SOLVER_PARTICLE_CONTACT_LIST)

def pad_physics_matches(physics: Any, coupling: str) -> bool:
    """Returns whether ``physics`` already states ``coupling``, so a caller need not rebuild it [-].

    The route is a property of the solver config *class*, not of the manager class name: both routes share one manager,
    so a caller that changes :attr:`SensorsCfg.pad_coupling` after the task config was built has to compare the config
    itself. The old manager pair made the same statement through two class types; this is the same check against the
    coupling a run actually states.
    """
    solver_cfg = getattr(physics, "solver_cfg", None)
    expected = {
        PAD_COUPLING_PROXY: resolve_symbol("CouplerProxyCfg")[0],
        PAD_COUPLING_COUPLED: resolve_symbol("CouplerAdmmCfg")[0],
    }.get(coupling)
    if expected is None:
        return False
    return (
        isinstance(solver_cfg, expected)
        and str(getattr(physics, "class_type", "") or "") == MANAGER_CLASS_TYPE
    )


def soft_body_solver(
    physics: Any,
    iterations: int = VBD_ITERATIONS,
    coupling_mode: str = "two_way",
) -> Any:
    """Returns a task's physics block on the **ADMM** coupling, everything else as it was.

    The two-way route, stated as a function rather than as a second copy of a config: the rigid entry is the task's own
    solver block — the same object, so the grasp this task measured is the grasp this variant runs — and the soft entry
    is VBD, with the collision pipeline and the sub-step count carried over unchanged.

    ADMM is symmetric by construction, so ``coupling_mode="one_way"`` is refused here; a one-way solve is the proxy
    route's ``proxy_relaxation=0`` statement (:func:`pad_solver`).

    Args:
        physics: The task's :class:`~isaaclab_newton.physics.NewtonCfg`.
        iterations: VBD iterations per sub-step [-]; see :data:`VBD_ITERATIONS`.
        coupling_mode: ``"two_way"`` only; ``"one_way"`` is refused.

    Returns:
        A new ``NewtonCfg`` whose ``class_type`` is the pad manager's.
    """
    return pad_solver(
        physics,
        coupling=PAD_COUPLING_COUPLED,
        iterations=iterations,
        coupling_mode=coupling_mode,
    )


def pad_solver(
    physics: Any,
    coupling: str = PAD_COUPLING_PROXY,
    iterations: int = VBD_ITERATIONS,
    coupling_mode: str = "two_way",
) -> Any:
    """Returns a task's physics block with the solver a stated **coupling** names, everything else as it was.

    The one statement a run makes about how a pad meets the rigid solve, dispatched **by name** so that a third coupling
    is an entry in :data:`PAD_COUPLINGS` rather than a branch in a caller. Both routes take the task's own solver block,
    sub-step count and collision pipeline, so the grasp a task measured is the grasp this run makes whichever one it
    states — what changes is where the particle-against-rigid contact is resolved.

    **The default is the proxy**, so a task, a tool and a sheet that declare a pad and say nothing else all run the
    route whose body force is the one its own solve applied; :data:`PAD_COUPLING_COUPLED` is what a study states to put
    the ADMM solve in the graph.

    Args:
        physics: The task's :class:`~isaaclab_newton.physics.NewtonCfg`.
        coupling: One of :data:`PAD_COUPLINGS`; :data:`PAD_COUPLING_PROXY` when a caller states none.
        iterations: VBD iterations per sub-step [-].
        coupling_mode: ``"two_way"`` or ``"one_way"`` [-]; ADMM supports two-way only.

    Returns:
        A new ``NewtonCfg`` naming the manager that coupling is built on.

    Raises:
        ValueError: If the coupling or the mode is not one this framework carries, with the ones it does rather than a
            ``KeyError``: this is read from a config, and a config error should name the field it came from.
    """
    if coupling not in PAD_COUPLINGS:
        raise ValueError(
            f"{coupling!r} is not a pad coupling this framework carries; it carries {', '.join(PAD_COUPLINGS)}"
        )
    if coupling_mode not in ("one_way", "two_way"):
        raise ValueError("coupling_mode must be 'one_way' or 'two_way'.")
    if coupling == PAD_COUPLING_COUPLED and coupling_mode == "one_way":
        raise ValueError(
            "the ADMM coupling is symmetric and cannot run one-way; state 'proxy' for a one-way pad or "
            "coupling_mode='two_way'"
        )
    manager_class()
    if pad_physics_matches(physics, coupling):
        return physics

    NewtonCfg = resolve_symbol("NewtonCfg")[0]
    CouplerProxyCfg = resolve_symbol("CouplerProxyCfg")[0]
    CouplerAdmmCfg = resolve_symbol("CouplerAdmmCfg")[0]
    entries = _pad_entries(physics, iterations)
    if coupling == PAD_COUPLING_PROXY:
        solver_cfg = CouplerProxyCfg(
            class_type=MANAGER_CLASS_TYPE,
            entries=entries,
            proxies=_pad_proxies(coupling_mode),
            iterations=1,
        )
    else:
        solver_cfg = CouplerAdmmCfg(
            class_type=MANAGER_CLASS_TYPE,
            entries=entries,
            contact_pairs=None,
            iterations=5,
        )
    collision = physics.collision_cfg
    if collision is not None and hasattr(collision, "soft_contact_margin"):
        # Rebuilt rather than set in place: the config is a ``@configclass`` and may be a nested default another config
        # also holds, and `replace` runs the class's own ``__post_init__`` on the new block.
        collision = replace(collision, soft_contact_margin=PAD_SOFT_CONTACT_MARGIN)
    return NewtonCfg(
        num_substeps=physics.num_substeps,
        debug_mode=physics.debug_mode,
        use_cuda_graph=physics.use_cuda_graph,
        solver_cfg=solver_cfg,
        collision_cfg=collision,
        default_shape_cfg=physics.default_shape_cfg,
    )
