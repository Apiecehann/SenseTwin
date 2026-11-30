"""The origin conventions: what "above the object's origin" means for each spawn mode.

A cup's origin is at its base and a centred primitive's is its middle, so the grasp height, the spawn height and "half
the object's height" each mean something different per mode; every helper here resolves one of them through the mode
rather than letting a caller remember the convention. It is separate from :mod:`tasks.move_cup.assets` because the task
config derives its grasp from it, and the profile it reads is in :mod:`tasks.move_cup.assets_profile`.
"""

from __future__ import annotations

from tasks.kit import (
    TABLE_HEIGHT,
    cube_com_height_above_origin,
    cube_grasp_height,
    cube_origin_to_top,
    cube_spawn_z,
    cube_top_grasp_straddles_mass,
    side_grasp_height,
)
from tasks.move_cup.assets_modes import (
    BOX_MODES,
    CUP_HEIGHT,
    CupSpawnMode,
    as_spawn_mode,
    cup_box_size,
    cup_rod_size,
)
from tasks.move_cup.assets_profile import (
    REFERENCE_CUP_COM_HEIGHT,
    REFERENCE_CUP_HEIGHT,
    REFERENCE_CUP_SIDE_GRASP_HEIGHT,
)


CUP_BASE_Z: float = 0.002
"""Height of a USD cup's *origin* above the surface [m] (the cup origin is at its base)."""


def cup_com_height_above_origin(mode: CupSpawnMode) -> float:
    """Returns the height of an object's centre of mass above its own origin [m].

    **Zero for both procedural primitives, and 50.62 mm for the reference cup**, and that asymmetry is the point: a cube
    and a proxy cylinder are spawned centred on their origins with a uniform density, so their centre of mass *is* the
    origin, while the cup's origin is at its base and its mass sits a third of the way up it. Every height this task
    expresses "above the origin" therefore means "above the mass" for one mode and "above the table" for another unless
    it is resolved through here — which is the same trap :func:`cup_origin_to_top` exists for, one quantity further in.

    Args:
        mode: How objects are spawned.

    Returns:
        Height above the object's origin [m].
    """
    mode = as_spawn_mode(mode)
    if mode is CupSpawnMode.USD:
        return REFERENCE_CUP_COM_HEIGHT
    return cube_com_height_above_origin()


def cup_side_grasp_height(mode: CupSpawnMode) -> float:
    """Returns the height above the object's origin at which a **side** approach should close [m].

    A side grasp's pads close *along* the approach axis, so the contact height is the tool's height and the palm ends up
    **behind** the finger origins instead of above the object. That makes this height free in a way a top-down grasp's
    never is — and it also makes it the one lever that can put the pads on an object's **centre of mass**, which is what
    a grip needs if it is not to hang the object from a point above its own weight.

    It is resolved per mode because the number that means "the object's middle" is the mode's own centre of mass:

    * **a centred primitive: 0**, i.e. the origin, which is the middle. Measured on the 90 mm proxy cylinder over eight
      pinned layouts. At the 45 mm this field used to carry for *every* mode the pads closed on the cylinder's **rim**
      (a patch 34-55 mm above its centre of mass) and the run was **0/8**, with a hand-relative slip of **254.34 mm**;
      at the centre it is **8/8** with **3.87 mm**. Same object, same layouts, same everything else.
    * **the reference cup: 45 mm**, kept as the measured value rather than the 50.62 mm of its centre of mass, because
      the height was swept on *that* object and 45 mm is the middle of a plateau that ends at 55 mm, where 7 of 8 cycles
      are abandoned by a singular solve. Deriving it would move it 5.6 mm towards that edge on no evidence.

    **And the palm has to clear the table, which is a bound the object's own spawn height sets.** A 60 mm cube is
    centred only 30 mm up, so closing at its centre would put the palm's lowest vertex 2 mm *into* the table: the derived
    height is therefore the centre of mass raised to whatever keeps :data:`SIDE_GRASP_TABLE_MARGIN` of air under the
    palm, which for the cube is 7 mm and for the taller proxy cylinder is no bound at all. The cube's own derivation is
    :func:`tasks.kit.cube_side_grasp_height`, which this forwards to for the procedural modes.

    Args:
        mode: How objects are spawned.

    Returns:
        Height above the object's origin [m].
    """
    mode = as_spawn_mode(mode)
    if mode is CupSpawnMode.USD:
        return REFERENCE_CUP_SIDE_GRASP_HEIGHT
    return side_grasp_height(
        com_height_above_origin=cup_com_height_above_origin(mode), spawn_z=cup_spawn_z(mode)
    )


def top_grasp_straddles_mass(mode: CupSpawnMode) -> bool:
    """Returns whether a top-down grasp can put the object's **centre of mass inside the pads' face** [-].

    The question the grasp height turns on, and it is answered by the object's own height: the face's midpoint is
    44.95 mm below the tool point and the palm's lowest vertex 7.57 mm below it, so an object taller than **74.76 mm**
    cannot have its mass straddled without the palm entering its top (see
    :func:`hardware.robots.franka.top_grasp_max_straddling_height`).

    Args:
        mode: How objects are spawned.

    Returns:
        ``True`` when the mass can be inside the face — the regime the 60 mm cube is in, and the one a 90 mm cylinder
        is not.
    """
    mode = as_spawn_mode(mode)
    if mode in BOX_MODES:
        return cube_top_grasp_straddles_mass(cup_box_size(mode))
    from hardware.robots.franka import top_grasp_max_straddling_height

    return 2.0 * cup_origin_to_top(mode) <= top_grasp_max_straddling_height()


def cup_grasp_height(mode: CupSpawnMode, clearance: float) -> float:
    """Returns the tool height above the object's origin at which a **top-down** grasp should close [m].

    Two regimes, and which one an object is in is decided by :func:`top_grasp_straddles_mass`.

    * **the mass can lie inside the face** — the 60 mm cube. The pads' flat face straddles the centre of mass, and *where
      it lands on the object* is what holds it: the pad's own edges block rotation geometrically, so gravity never has to.
      The height is the lowest that puts the **whole window above the mass** — 53.73 mm above the cube's origin — and the
      palm is not what binds (its clearance there is 16.16 mm).
    * **it cannot** — the 90 mm cylinder, 15 mm past the bound. The face is then placed **as high on the object as it
      goes**: its top edge level with the object's top, which is **81.17 mm** above a proxy cylinder's origin, leaving the
      centre of mass below the face with the longest restoring lever the hand can give it. The height the palm's clearance
      alone derived was **55 mm**, 1.27 mm *above* the mass rather than across it.

    **The rates that separated those two heights do not separate them on the shipped code.** Measured on **eight pinned
    layouts** when this height was chosen — before the close was re-aimed at the object's face
    (`control.scripted`, `docs/06-control` §5b) — the clearance height scored **1/8** and the top bite **3-4/8** (4/8
    once, 3/8 in a paired re-run, and 0/8 at 91 mm where the face overhangs the rim). On the shipped code both complete
    the cycle on the **16-layout paired design** (`tools/diag_grasp.py --repeat 16 --noise 0.030 --seed 7`, horizon
    lifted): **16/16** at 55 mm and **16/16** at 81.17 mm. So the choice rests on the geometry — where the window lands —
    and not on a rate.

    The second regime is the *second-best* mechanism, and the sweep says so plainly: a side grasp at the object's own
    centre of mass is **8/8** on the same layouts. A resting mass can be straddled; a hanging one is only
    ever swung back.

    **The reference cup is excluded from both, on purpose.** Its top-down grasp is already known to be impossible rather
    than merely poor: its straight **lip** is the widest thing in the pads' 63.6 mm span, so keeping the palm clear of
    the rim needs the tool at 106 mm or more while keeping the pads off the lip needs 79 mm or less, and no height
    satisfies both. Moving it to the top bite would land the pads exactly on that lip, with no
    measurement behind the change; the side approach is what that object carries, and its top-grasp height stays the
    palm-clearing one it has always had.

    Args:
        mode: How objects are spawned.
        clearance: The palm clearance the caller's regime uses [m] — a *task* constant rather than one of this module's,
            which is why it is passed in rather than imported: the dependency runs this way round.

    Returns:
        Height above the object's origin [m].
    """
    mode = as_spawn_mode(mode)
    if mode in BOX_MODES:
        # The cube's own regime — its mass lies inside the pads' face — so the height is the object's top plus the
        # clearance that keeps the *palm* off it. Each box's clearance is its own: a window below the tool point does not
        # fit a 25 mm object at the height it clears a 60 mm one (`tasks.kit.DIE_GRASP_CLEARANCE`).
        return cube_grasp_height(clearance, cup_box_size(mode))
    if mode is CupSpawnMode.USD or top_grasp_straddles_mass(mode):
        return cup_origin_to_top(mode) + clearance
    from hardware.robots.franka import FRANKA_PAD_FACE_BELOW_TOOL

    return cup_origin_to_top(mode) + FRANKA_PAD_FACE_BELOW_TOOL[0]


def cup_origin_to_top(mode: CupSpawnMode) -> float:
    """Returns the height of an object's top above its own origin, for a spawn mode.

    The modes do not share an origin convention, and that is not a detail: a proxy cylinder and a cube are centred on
    their origins, while the reference cup's origin is at its base. So "half the object's height" is the *top* of a cube
    and the *middle* of a reference cup, and any height expressed relative to the origin silently means something
    different in each mode. This function is what lets the task state the requirement instead — a grasp point is derived
    from the top of the object, whichever object it is (see :data:`tasks.move_cup.cfg.GRASP_HAND_CLEARANCE`).

    Args:
        mode: How objects are spawned.

    Returns:
        Height above the object's origin [m].
    """
    mode = as_spawn_mode(mode)
    if mode is CupSpawnMode.USD:
        return REFERENCE_CUP_HEIGHT
    if mode in BOX_MODES:
        return cube_origin_to_top(cup_box_size(mode))
    rod = cup_rod_size(mode)
    if rod is not None:
        return 0.5 * rod[1]
    return 0.5 * CUP_HEIGHT


def cup_spawn_z(mode: CupSpawnMode) -> float:
    """Returns the spawn height of an object's origin for a spawn mode.

    The modes disagree because their origins do: a centred primitive (a proxy cylinder, a cube) sits half its height
    above the surface, while the reference cup mesh has its origin at the base.

    Args:
        mode: The spawn mode.

    Returns:
        Origin height in the world [m].
    """
    mode = as_spawn_mode(mode)
    if mode is CupSpawnMode.USD:
        return TABLE_HEIGHT + CUP_BASE_Z
    if mode in BOX_MODES:
        return cube_spawn_z(cup_box_size(mode))
    rod = cup_rod_size(mode)
    if rod is not None:
        return TABLE_HEIGHT + 0.5 * rod[1]
    return TABLE_HEIGHT + 0.5 * CUP_HEIGHT
