"""The geometry a task derives from an object's own size: where a grasp closes and how wide the jaws end.

Every helper here reads one dimension out of a box's ``(x, y, z)`` and answers a question a task config asks — the
height of the top above the origin, the height a top or a side grasp closes at, the radius the pads close around, and
the width the jaws stop at. They are separate from :mod:`tasks.kit_objects` because a task *config* reads these while
an asset builder reads the spawners, and the measured numbers themselves are quoted by ``docs/``.
"""

from __future__ import annotations

from sensetwin.envs.kit_objects import CUBE_SIZE, GRASP_INTERFERENCE_SOLID, SIDE_GRASP_TABLE_MARGIN
from sensetwin.envs.kit_scene import TABLE_HEIGHT


def cube_origin_to_top(size: tuple[float, float, float] = CUBE_SIZE) -> float:
    """Returns the height of a cube's top above its own origin [m].

    The cube is centred on its origin, so this is half its height — the fact that makes any height expressed "above the
    origin" and any height expressed "above the top" different numbers, which is why it is a function.

    **The size is a parameter rather than the module constant**, so that a named object can be the same box at another
    shape: a die is a cube one size down and a bar is the same box with three different edges. Every helper below reads
    the one dimension it means out of the ``(x, y, z)`` tuple — a height or the width the jaws close across — rather than
    a single edge length that would be right for one of them and silently wrong for the others.

    Args:
        size: The box's own ``(x, y, z)`` edge lengths [m]; :data:`CUBE_SIZE` unless a named object states its own.
    """
    return 0.5 * size[2]


def cube_spawn_z(size: tuple[float, float, float] = CUBE_SIZE) -> float:
    """Returns the height of a box's origin at spawn [m]: centred, so half its height above the surface.

    Args:
        size: The box's own ``(x, y, z)`` edge lengths [m]; see :func:`cube_origin_to_top`.
    """
    return TABLE_HEIGHT + 0.5 * size[2]


def cube_com_height_above_origin() -> float:
    """Returns the height of the cube's centre of mass above its own origin [m] — zero, because it is centred."""
    return 0.0


def cube_contact_radius(size: tuple[float, float, float] = CUBE_SIZE) -> float:
    """Returns the radius the pads close around on a cube [m].

    A cube's face is vertical and flat at every height, so it has one radius — and the *reason* is the point of the
    object: a cylinder presents a curved surface that a pad touches along a line, while a cube presents a **plane**,
    which is what lets a top-down grasp close on the walls below the top face instead of being blocked by an
    overhanging lip.

    Args:
        size: The box's own ``(x, y, z)`` edge lengths [m]; see :func:`cube_origin_to_top`.
    """
    return 0.5 * size[1]


def cube_contact_height(size: tuple[float, float, float] = CUBE_SIZE) -> float:
    """Returns the height above the cube's base at which the pads take their bite [m].

    A cube is uniform: the pads take their bite wherever the grasp height puts them, and for a top-down grasp that is
    just under the top face. Reported as the object's own half-height, which is what a caller means by "the height of
    the bite" when the material is solid.

    Args:
        size: The box's own ``(x, y, z)`` edge lengths [m]; see :func:`cube_origin_to_top`.
    """
    return 0.5 * size[2]


def cube_grasp_interference() -> float:
    """Returns how far past the cube's surface each pad is commanded to stop [m]; see :data:`GRASP_INTERFERENCE_SOLID`."""
    return GRASP_INTERFERENCE_SOLID


def cube_grasp_width(size: tuple[float, float, float] = CUBE_SIZE) -> float:
    """Returns the gripper's closed endpoint for a cube [m, per jaw].

    The grip is set by how far past the object's surface the jaws are driven, so the width follows from the object: the
    radius the pads close around, less the press a solid object can take.

    Args:
        size: The box's own ``(x, y, z)`` edge lengths [m]; see :func:`cube_origin_to_top`.
    """
    return cube_contact_radius(size) - cube_grasp_interference()


def cube_top_grasp_straddles_mass(size: tuple[float, float, float] = CUBE_SIZE) -> bool:
    """Returns whether a top-down grasp can put the cube's **centre of mass at the pads' face** [-].

    The question a *centred* grasp height turns on, and it is answered by the object's own height: the face's midpoint is
    44.95 mm below the tool point and the palm's lowest vertex 7.57 mm below it, so an object taller than **74.76 mm**
    cannot have its mass at the face's midpoint without the palm entering its top (see
    :func:`hardware.robots.franka.top_grasp_max_straddling_height`). A 60 mm cube is well inside that, and being inside
    it is what lets the cube take the *other* reading of the same face — the whole of it above the mass, which is the one
    :data:`CUBE_GRASP_CLEARANCE` is set on. A taller object has to take the centred one because the palm's clearance is
    what runs out first.

    Args:
        size: The box's own ``(x, y, z)`` edge lengths [m]; see :func:`cube_origin_to_top`.
    """
    from sensetwin.robots.franka import top_grasp_max_straddling_height

    return 2.0 * cube_origin_to_top(size) <= top_grasp_max_straddling_height()


def cube_grasp_height(clearance: float, size: tuple[float, float, float] = CUBE_SIZE) -> float:
    """Returns the tool height above a cube's origin at which a **top-down** grasp should close [m].

    The height is the object's top plus the clearance that keeps the palm off it: for the shipped 60 mm cube, 30 + 23.73
    = **53.73 mm**, which is also the height at which the pads' 17.56 mm face has its lower edge on the object's centre
    of mass (:data:`CUBE_GRASP_CLEARANCE`).

    Args:
        clearance: The palm clearance the caller's regime uses [m] — a *task* constant rather than one of this module's,
            which is why it is passed in rather than imported: the dependency runs this way round.
        size: The box's own ``(x, y, z)`` edge lengths [m]; see :func:`cube_origin_to_top`.

    Returns:
        Height above the cube's origin [m].
    """
    return cube_origin_to_top(size) + clearance


def side_grasp_height(*, com_height_above_origin: float, spawn_z: float) -> float:
    """Returns the height above an object's origin at which a **side** approach should close [m].

    A side grasp's pads close *along* the approach axis rather than below the finger origins, so the contact height is
    the tool's height and the palm ends up **behind** the fingers instead of above the object. That makes this height
    free in a way a top-down grasp's never is — and it is therefore the one lever that can put the pads on an object's
    **centre of mass**, which is what a grip needs if it is not to hang the object from a point above its own weight.
    Measured on a 90 mm cylinder over eight pinned layouts: at a height that put the pads on its *rim* the run was
    **0/8** with a hand-relative slip of **254.34 mm**; at its centre it is **8/8** with **3.87 mm**.

    The palm then sets the floor. It hangs ``FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE`` = 32 mm below the tool point, so a
    short object cannot be grasped at its own centre without driving the palm into the table: at 30 mm above a cup's
    base — 2 mm of penetration — the palm's contact sensor reads **613 N**, which is the table and not the object. The
    answer is the centre of mass raised to whatever keeps :data:`SIDE_GRASP_TABLE_MARGIN` of air under the palm.

    Both inputs are the object's own, which is why they are arguments rather than this module's constants: a tall centred
    primitive's centre is above the floor and the floor never binds, while a 60 mm cube's centre is only 30 mm up and
    the floor gives **7 mm**.

    Args:
        com_height_above_origin: Height of the object's centre of mass above its origin [m].
        spawn_z: Height of the object's origin when it rests on the table [m].

    Returns:
        Height above the object's origin [m].
    """
    from sensetwin.robots.franka import FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE

    table_floor = FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE + SIDE_GRASP_TABLE_MARGIN - spawn_z
    return max(com_height_above_origin, table_floor)


def cube_side_grasp_height(size: tuple[float, float, float] = CUBE_SIZE) -> float:
    """Returns the height above a cube's origin at which a **side** approach should close [m].

    The cube's own case of :func:`side_grasp_height`: its centre of mass *is* its origin, but it sits only 30 mm up, so
    the palm's clearance is what decides the number — **7 mm**, not 0.

    Args:
        size: The box's own ``(x, y, z)`` edge lengths [m]; see :func:`cube_origin_to_top`.
    """
    return side_grasp_height(com_height_above_origin=cube_com_height_above_origin(), spawn_z=cube_spawn_z(size))
