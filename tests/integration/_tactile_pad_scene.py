"""The scene every tactile pad case owns a piece of: the pad entry, the builders, and the values they are stated at.

`tests/integration/test_tactile_pad.py` and the files beside it are one subject split across files, and every case
there builds its own scene — so the entry a pad is glued with, the three builders the cases call, and the numbers
those scenes are stated at live here rather than restated per file: the standoff a mounting face sits at, the two
viscosities the scenes are built with, the bounds the closing cases read their own press against, and the launch
counters a build is measured with.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from deps.newton_pad import PAD_COUPLING_COUPLED  # noqa: E402
from hardware.sensors.kinds import SensorCfg  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg, MoveCupTactileCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402


PAD = "franka_pad_lattice"
"""The pad a sheet names. `hardware.sensors.pad.PAD_LATTICE_CELLS` is what its body is: **675 particles**, 1,960 tets."""

Q = 0.7071067811865476
"""``sin(45 deg)`` [-]: the quaternion the quarter turn about ``x`` that lays a pad on a jaw is written with."""

STANDOFF = 0.0069253
"""How far a pad's contact face stands off its jaw's own face plane [m].

The pad is 5.9253 mm thick and its mounting face sits 1 mm clear of the jaw — the clearance is what keeps the gel's 0.5
mm particle radius (plus the pipeline's 0.25 mm margin) outside the jaw's convex hull.
"""

PAD_CENTRE_Z = 0.027
"""Where the pad's centre sits along the jaw [m]: the jaw's own face runs 0.13..53.86 mm in its link frame."""

FREE_SPACE_PLANE_MM = 0.05
"""The deepest a pad may read while nothing is touching it [mm], with the arm at its fastest.

**A reading that changes with the arm is a reading of the arm**, and the plane is where that was still true. A gel glued
to a jaw is *carried* by it and read after that step's sub-steps, so whatever the gel does not take up rigidly stands
between the pad and the frame its rays are stated in. :func:`hardware.sensors.tactile.pad_flow` takes that residual off
the markers; :meth:`hardware.sensors.vbts.VbtsRenderer._cast` takes it off the plane, off the same glued vertices whose
mean motion it is. Measured over this file's own approach, whose fastest control step moves the jaw **9.26 mm**
(0.2775 m/s), the transport spans **-0.0695 .. +0.0087 mm** on one pad and **-0.0692 .. +0.0000 mm** on the other — one
rigid motion seen by two mirrors — and with it off the pair reads **0.0003 mm** (this file prints both), against the
**0.0552 mm** a 2 mm indenter push makes at its deepest (`tools/diag_tactile.py`) and the **0.2813 mm** this file's own
close moves a marker by. A gel that is not carried at all leaves the coat **28.68 mm** behind its own frame and this plane
saturates at the grid's own 3 mm clip.
"""

APPROACH_STEPS = 30
"""Control steps of the scripted cycle the free-space readings are taken over [-] — the approach, where the arm is fastest."""

FREE_SPACE_FLOW_MM = 0.1
"""How far a pad's markers may move while nothing is touching it [mm], with the arm at its fastest.

The marker half of :data:`FREE_SPACE_PLANE_MM`, and the harder half: a marker's *lateral* position sees the whole of
the gel's one-sub-step transport lag where the plane sees only its ``z``. Measured on this tier's cycle at 0.2775 m/s
before that lag was taken off (:func:`hardware.sensors.tactile.pad_flow`), the flow read **0.73 px** — larger than the
whole press that follows — so a flow that is not corrected for the pad's own motion is a reading of the arm, which is
the failure this file exists against. Corrected, the same approach reads at most **0.0031 mm** — **0.0025 px** on this
file's own **1.25 mm/px** entry.
"""

PRESS_STEPS = 160
"""Control steps of the scripted cycle up to the grasp's own press [-].

The close begins at control step 98 and now **ends** rather than running away: its criterion reads the pads
(``control.scripted.PAD_GRASP_PRESS``), so the phase hands over on its own 64-step ramp at 162 and the cycle goes on to
the lift. 160 is inside that close and past its deepest press on this object — the pair's *panels* read **0.4881 /
0.4908 mm**, against the **0.0003 mm** the same pair reads in free
space above. Beside it the particle press the criterion reads is **0.7696 / 0.7776 mm** at the handover, and the spread is the
scene's: two runs of this same case differ in it: the two are different instruments of
the same press — the ray cast at the coat, and the coat's own displacement relative to the layer glued to the jaw — and
this case reads the panel, because the panel is what a policy sees.
"""

PRESS_FLOW_MM = 0.15
"""How far a pad's markers must have moved by the press [mm], which is what makes the sensor a sensor.

Measured at the same step: the furthest marker of the pair has moved **0.2813 mm** and the median one **0.1369-0.1380
mm**, against at most **0.0025 mm** over this file's own free-space window. The bound sits between them, because the
thing it has to catch is a pad whose markers do not move at all — which is what a picture of a depth ramp under a fixed
grid of dots is, and what this tier drew before its grid had a lens. **The press's marker motion grew when the carry moved
into the sub-step**, and not because the press did: a gel the solver advects and the contact grips slides against the
object instead of being teleported along its face, so the coat shears further across the same press than a rigid write
ever let it. It reads **0.28 mm** now against the **2.25-2.37 mm** it read while the law the solve integrated was a mean
of the gel's spring with a rigid shape's own number, i.e. **5.66x** the material (`docs/04-hardware` §14.2).
"""

PRESS_DEPTH_MM = 0.1
"""The deepest a *touched* pad's plane must read over the press [mm].

Twice :data:`FREE_SPACE_PLANE_MM`, which is the bound the free-space window above asserts at **every** step while
nothing is touching either pad: what this separates is a pad that says nothing about the contact, and the free-space half
is what makes the floor a number rather than an assumption. Set from both ends measured on this scene — the close that
runs to its handover reads **0.4908 mm**, and a pad nothing is touching reads
**0.0003 mm** — so the bound is below every press a touched pad has shown and twice what a pad at rest reads.

It is deliberately not a fraction of the press, for the reason the pad's own criterion gives
(``control.scripted.PAD_GRASP_PRESS``): how much of the plane a press fills is the contact area's business and where the
run ends is the chaos's, so a bound on the press itself would be a bound on which run happened.
"""

GRASP_VISCOSITY = 29.76
"""The viscosity the play scene's gel is built with [Pa s] — the bound at which the damping penalty stops dominating.

**A coat that cannot follow its frame cannot carry an object.** VBD writes the tet damping into the Hessian as a penalty of
stiffness ``k_damp / dt`` on one sub-step's change of metric, and on this scene's own sub-step — ``sim.dt`` **1/600 s** over
``num_substeps`` **10** — the material's own **1.7857e4 Pa s** is **600x** the gel's own shear modulus
(:data:`hardware.sensors.gel_material.GEL_VISCOSITY`, `docs/04-hardware` §14.2, where that ratio is what refuses a *free*
mounting face). Measured on this scene, the same ratio is what a carried object pays: over the first 60 steps of the lift
the cube slides **6.359 mm** inside the hand and turns **4.49 deg**, with each pad still reading **0.82 mm** of press at the
end of it. The bound is where that penalty is the elasticity rather than a multiple of it — the gel's ``k_mu``
**1.7857e5 Pa** times the sub-step **1/6000 s** = **29.76 Pa s** — and it sits *inside* the measured plateau rather than at
its edge: the same window at **1e3 Pa s** reads **0.817 mm**, at **1 Pa s** **0.740 mm**, and at **1e4 Pa s**, one decade
under the material's own, **4.361 mm**. So the gel a *grasp* is built with is a bound and not a fit, and it is stated by
the sheet a run is handed (`examples/render-video-tactile-cube/pads.yml`) as well as here; each arm is one edit — the same
scene with ``_entry(..., gel_viscosity=...)`` — over the same 60 steps.
"""

NARROW_VISCOSITY = 1.0
"""The viscosity the narrow case's gel is built with [Pa s] — the number its own committed readings were taken at.

Not the material's own **1.7857e4** (:data:`hardware.sensors.gel_material.GEL_VISCOSITY`, `docs/04-hardware` §14.2),
because what this case's criterion reads is a pad that **reads nothing**, and a pad reads nothing once its gel has
stopped. The relaxation time is the viscosity over the shear modulus — **79.2 ms** at the gel's own, which this scene's
pacing makes **19 control steps** — so at it the coat is still flowing after the object is gone and the reading stays
above the floor for tens of steps more. Measured by running this case at the two numbers over the same **200-step**
window: met at the same control step **138**, the cycle ends **189** on one run at the material's own viscosity and is
still running at **280** on two others, where at this number it ends **4 to 12** steps after the contact. It is the same
number `tests/hardware/_gel_scene.py` states (``ELASTIC_DAMPING``): a *settled* press cannot see the
viscosity at all (§14.2), and what a reading can see is the time the press takes to arrive.
"""

FACE_ANGLE_MRAD = 20.0
"""How far each pad's face may sit off the object's own face **at the pads' first contact** [mrad].

**The number the free spin fails.** A top-down grasp leaves the jaws' closing axis a free spin about the approach, and
carried from the grasp-ready pose it arrives **78.8 mrad (4.5 deg)** off the cube's face normal — which over the pad's own
40 mm face is a **3.15 mm** wedge, so the pads meet the cube on one edge and pinch that corner
(`test_a_free_closing_axis_meets_the_cube_on_an_edge` measures it). Aimed at the object's own face
(`control.scripted.CLOSING_AXIS_OBJECT`) the same moment reads **0.9-1.3 mrad**: the residual of the IK's tracking, and an
order of magnitude inside this bound. Twenty is deliberately loose against that residual and well inside the 79 it
replaces, because what this case separates is a *geometric* wedge from a tolerance.

**It is read at the first contact, and that is what the carry changed.** The angle used to be read at the *deepest press*,
where the aimed case sat at the IK's own residual. A gel that grips does not leave the object alone: the grip loads the
cube and the cube answers by tilting, so by the deepest press of the aimed close the two faces have drifted **9.7-29.2 mrad**
apart with the cube's own tilt most of it — a measurement of the object under load rather than of where the jaws arrived.
The approach geometry is the claim, so the first contact is where it is read on both arms.
"""

CLOSE_HANDOVER_STEPS = 20
"""Control steps after the close's own budget within which the cycle must hand over to the lift [-].

The close is a gate: its budget still has to be spent and the criterion has to hold at the end of it, so the handover
cannot come before the ramp's own length — 65 steps on this object against the 60 it ships as a floor
(``control.scripted.close_steps_needed``). Twenty covers the rounding and the debounce, and the failure it separates is a
close that never ends at all: with the contact sensor as its instrument the phase was still ``close`` at control step
**300** and the cycle never lifted.
"""


def _build_play(closing_axis: str = "auto", coupling: str = PAD_COUPLING_COUPLED) -> MoveCupEnv:
    """Builds the recording's own variant — the *play* config — with the same pair of pads.

    `tools/render_video.py` records `MoveCupPlayCfg`, and this test holds the tool's own scene to the tool's own claim:
    the play variant's reset lays a fixed cycle out, so the scripted approach is the descent the recording shows and the
    pads are in free space for all of it. A registered task's reset samples its command, which is a different arm at a
    different speed and a scene where "nothing is touching the pad" is an assumption rather than a statement.

    **The pads are built at :data:`GRASP_VISCOSITY`**, which is the one material number the cube's own sheets state: this
    is a scene that *carries* an object, so the coat has to be one that follows its frame, and the material's own
    **1.7857e4 Pa s** is 600x the gel's elasticity over a sub-step. The cube case and the sheets move together because
    they are one scene — the narrow case below is the one that states its gel for a different reason.

    Args:
        closing_axis: What the task states for ``grasp_closing_axis`` [-]. ``"auto"`` is what a sheet with pads on a
            top-down grasp resolves to ``"object"`` on its own, so anything else here is a *control arm*: ``"free"`` is
            the same scene with nothing aiming the jaws.
        coupling: What the sheet states for ``pad_coupling`` [-], one of
            :data:`deps.newton_pad.PAD_COUPLINGS`. The scene is otherwise identical, which is what makes the two
            couplings comparable at all: they take the same rigid solver block, sub-step count and collision pipeline.
    """
    base = MoveCupTactileCfg()
    entries = (
        *base.sensors.entries,
        _entry("pad_left", "panda_leftfinger", -1.0, gel_viscosity=GRASP_VISCOSITY),
        _entry("pad_right", "panda_rightfinger", +1.0, gel_viscosity=GRASP_VISCOSITY),
    )
    cfg = MoveCupPlayCfg(
        grasp_closing_axis=closing_axis,
        sensors=type(base.sensors)(entries=entries, pad_coupling=coupling),
    )
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    return MoveCupEnv(cfg)


def _build_narrow(mode: str) -> MoveCupEnv:
    """Builds the same play variant on a stated object, which is what the narrow case measures on.

    `_build_play` is this scene on the sheet's *default* object, the benchmark's 60 mm cube; this one states the object,
    and the difference is the whole measurement: the same pads, the same close and the same solver, with a contact whose
    area is a quarter of the gel's face instead of more than all of it. **The gel here is built at
    :data:`NARROW_VISCOSITY`**, which the cube case states its own of, for the reason that constant gives: what ends *this*
    cycle is a pad that reads nothing, and at a viscosity the coat is still flowing through that reading is of the gel
    rather than of the object.
    """
    base = MoveCupTactileCfg()
    entries = (
        *base.sensors.entries,
        _entry("pad_left", "panda_leftfinger", -1.0, gel_viscosity=NARROW_VISCOSITY),
        _entry("pad_right", "panda_rightfinger", +1.0, gel_viscosity=NARROW_VISCOSITY),
    )
    cfg = MoveCupPlayCfg(cup_spawn_mode=mode, sensors=type(base.sensors)(entries=entries))
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    return MoveCupEnv(cfg)


def _entry(name: str, finger: str, side: float, *, gel_viscosity: float | None = None) -> SensorCfg:
    """Returns one jaw's tactile entry, on the side of the jaw the grasp gap is on.

    Args:
        name: The sensor's own name.
        finger: The body it is glued to.
        side: ``-1`` for the left jaw and ``+1`` for the right: the side of that body's own frame the grasp gap is on,
            and the sign of the quarter turn that lays the gel's mounting face against the jaw. The jaws are mirrored,
            so the same placement stated twice is two different sensors.
        gel_viscosity: The viscosity that jaw's gel is built with [Pa s], or ``None`` for the material's own. Both of this
            file's scenes state one and for two different reasons — :data:`GRASP_VISCOSITY` for the cube, which is
            carried, and :data:`NARROW_VISCOSITY` for the object whose contact ends the cycle.
    """
    return SensorCfg(
        name=name,
        kind="tactile",
        bind=finger,
        pad=PAD,
        pos=(0.0, side * STANDOFF, PAD_CENTRE_Z),
        rot=(side * Q, 0.0, 0.0, Q),
        width=32,
        height=32,
        pixel_size=0.00125,
        gel_viscosity=gel_viscosity,
    )


def _require_cuda_and_assets() -> None:
    """Skips unless a CUDA device and the robot asset set are available, the way the other scene tests do."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    status, _ = verify_asset(get_spec("franka_panda"))
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set franka_panda is {status.value}; run: python -m assets fetch franka_panda")


def _build() -> tuple[MoveCupEnv, dict[str, SensorCfg]]:
    """Builds the task's own scene with the pair of pads, one on each jaw.

    Returns:
        The environment, already reset and stepped once by its own construction, and the two entries.
    """
    _require_cuda_and_assets()
    base = MoveCupTactileCfg()
    entries = (
        *base.sensors.entries,
        _entry("pad_left", "panda_leftfinger", -1.0),
        _entry("pad_right", "panda_rightfinger", +1.0),
    )
    cfg = MoveCupTactileCfg(sensors=type(base.sensors)(entries=entries))
    InstanceCfg(num_envs=1).apply(cfg)
    return MoveCupEnv(cfg), {"pad_left": entries[-2], "pad_right": entries[-1]}


def _patch_counted(owner: type, name: str, counts: dict[str, int], key: str) -> Callable[[], None]:
    """Rebinds ``owner.name`` as a counter that forwards, and returns the call that puts it back.

    A Python counter sees only the calls Python makes, and the sub-step loop is **inside** the captured graph — which is
    the reading rather than an obstacle to it: a launch counted here is one the graph replays every control step.
    """
    original = None
    own = False
    for klass in owner.__mro__:
        if name in klass.__dict__:
            original, own = klass.__dict__[name], klass is owner
            break
    assert original is not None, f"{owner.__name__} has no {name} anywhere in its MRO"
    is_classmethod = isinstance(original, classmethod)
    function = original.__func__ if is_classmethod else original

    def counted(self_or_cls: object, *args: object, **kwargs: object) -> object:
        counts[key] += 1
        return function(self_or_cls, *args, **kwargs)

    setattr(owner, name, classmethod(counted) if is_classmethod else counted)

    def restore() -> None:
        if own:
            setattr(owner, name, original)
        else:
            delattr(owner, name)

    return restore


def _launches_at_capture(coupling: str) -> tuple[dict[str, int], MoveCupEnv]:
    """Builds the play scene on ``coupling`` with the launch counters installed **before** the build.

    The order is the whole measurement: the physics captures its CUDA graph while the scene is built, so a counter
    installed after it reads zero whatever the route does. The counters are uninstalled again before this returns, so
    what the caller steps afterwards is the shipped route rather than an instrumented one -- which is why the two cases
    that *step* this scene are the two that call it, and each reads the count of the coupling it builds: a count is a
    property of the graph the build captured, and a graph built twice is two builds.
    """
    import deps.newton_reaction as reaction
    from deps import newton_pad, newton_proxy
    from deps._upstream import resolve_symbol

    counts = {"reaction": 0, "apply": 0, "harvest": 0}
    original_launch = reaction.launch

    def counted_launch(*args: object, **kwargs: object) -> object:
        counts["reaction"] += 1
        return original_launch(*args, **kwargs)

    reaction.launch = counted_launch  # type: ignore[assignment]
    manager = (newton_pad if coupling == PAD_COUPLING_COUPLED else newton_proxy).manager_class()
    restores = (
        _patch_counted(manager, "_apply_reactions", counts, "apply"),
        _patch_counted(resolve_symbol("SolverVBD")[0], "coupling_harvest_proxy_wrenches", counts, "harvest"),
    )
    try:
        env = _build_play(coupling=coupling)
    finally:
        for restore in restores:
            restore()
        reaction.launch = original_launch  # type: ignore[assignment]
    return counts, env
