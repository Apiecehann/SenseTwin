"""The Panda hand's measured geometry: where the pads, the palm and the tool point are.

Everything here is a *length on the hand*, measured off the shipped articulation and expressed in the hand's own
frame, which is why :func:`sensetwin.robots.franka.franka_panda_cfg` never has to know them: a grasp's geometry is
what a task derives from these numbers, and the arm config only says how the arm is driven.

The hand's frame has ``+z`` out of the flange toward the fingers and the jaws open along ``±y``; the flat asset
authors the finger origins at ``(0, 0, 0.0584)`` in that frame (``payloads/base.usda``), so the tool point this
project controls is the asset's own finger midpoint and not an offset chosen here.
"""

from __future__ import annotations

__all__ = [
    "FRANKA_FINGER_MIDPOINT_HAND_Z",
    "FRANKA_PAD_FACE_BELOW_TOOL",
    "FRANKA_PAD_FACE_MID",
    "FRANKA_PAD_HALF_SPAN_SIDE",
    "FRANKA_PALM_LOWEST_BELOW_TOOL",
    "FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE",
    "top_grasp_max_straddling_height",
    "top_grasp_palm_clearance",
    "top_grasp_patch",
]

FRANKA_FINGER_MIDPOINT_HAND_Z: float = 0.0584
"""The tool point's ``z`` in the hand body's own frame [m].

The hand's frame has ``+z`` out of the flange toward the fingers and the jaws open along ``±y``, so the tool point this
project controls sits this far down ``+z`` with nothing on the other two axes. Measured off the live articulation over a
whole top-down cycle: every step reports the finger midpoint at hand-frame
``(0, 0, 0.0584)`` to within 0.1 mm, from the approach through the release. That is what makes a camera bolted to the
hand hold the same point in frame whatever the arm does — see the shipped ``wrist`` entry's ``eye``
(``docs/04-hardware`` §13.1).
"""

FRANKA_PALM_LOWEST_BELOW_TOOL: float = 0.00757
"""The palm's lowest collision vertex, **below the tool point**, in a top-down grasp pose [m].

The tool point this project controls is the midpoint of the two finger *origins*, which sit at the bottom of the palm —
so this is the whole of the hand's thickness between what is aimed and what can hit something. It is measured off the
hand's own collision mesh in the grasp pose and re-measured at **−7.57 mm** on this box's USD; it is what
:data:`tasks.move_cup.cfg.GRASP_HAND_CLEARANCE` is not.
"""

FRANKA_PAD_FACE_BELOW_TOOL: tuple[float, float] = (0.03617, 0.05373)
"""The pads' flat inner contact face, as ``(top, bottom)`` below the tool point, top-down grasp [m].

17.56 mm tall, and that is the whole of it: a pad contacts the object over this span and nowhere else. Measured from the
left finger's vertices within 2 mm of its innermost plane, which is the tolerance at which the face resolves to the
**17.4 x 17.6 mm** rectangle; looser tolerances start including the pad's bevels, tighter ones report a corner. See
:func:`hardware.robots.franka.top_grasp_patch` for the consequence.
"""

FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE: float = 0.032
"""The palm's lowest collision vertex below the tool point in a **side** grasp pose [m] — 32 mm, not 7.57.

The hand is rotated a quarter turn, so the body that has to clear the table is a different edge of the same palm.
"""

FRANKA_PAD_HALF_SPAN_SIDE: tuple[float, float] = (0.011, 0.010)
"""A side grasp's pads span ``h - 11 .. h + 10`` mm around the tool height [m].

A side grasp closes *along* the approach axis, so its pads sit beside the finger origins rather than hanging below them:
the contact height **is** the tool height, which is what makes a side grasp the only way to choose the height freely.
"""


FRANKA_PAD_FACE_MID: float = 0.04495
"""The pads' flat contact face's **midpoint** below the tool point [m] — ``(36.17 + 53.73) / 2``.

The height at which the object's centre of mass ends up when the face is centred on it, which makes this the tool height
above a goal at which an object is *released* where it is meant to end up. See
:data:`tasks.move_cup.cfg.MoveCupCfg.place_z_offset`.
"""


def top_grasp_max_straddling_height() -> float:
    """Returns the tallest object whose **centre of mass can be at the middle of the pads' face** in a top grasp [m].

    The requirement is that the pads' contact face can *reach* the mass the object hangs from with the palm still clear
    of the object's top: the face's midpoint is **44.95 mm** below the tool point, so putting it on the centre of mass
    puts the palm's lowest vertex ``44.95 - 7.57 =`` **37.38 mm** above it — and that is the whole half-height budget of
    the object the palm must clear:

    ``2 * (0.04495 - 0.00757) = 74.76 mm``

    **This is the centred bound, and it is not the same as the tangent one.** The patch's lowest edge reaches
    ``53.73 mm`` below the tool point, so an object up to ``2 * (53.73 - 7.57) = 92.3 mm`` tall can have its centre of
    mass *touched* by that edge — with the object's weight hanging from the very bottom of the pads and the palm at zero
    clearance. Neither is useful: the proxy cylinder is 90 mm, so it is inside the tangent bound and outside the centred
    one, and at the lowest height its palm allows (52.57 mm) the patch reaches just **1.16 mm** below its centre of mass.

    Derived rather than written down, because both measured constants are the hand's.

    **And an object short enough to clear the palm is better grasped past this bound than at it**, which is the cube's
    case rather than this function's: with the whole face above the mass the object hangs from the grip, and with the
    face crossing the mass it balances on it. Measured on the 60 mm cube at the **material's own** viscosity, moving the
    face's lower edge from 5.73 mm below the mass to on it takes the object's slide over the first 60 steps of the lift
    from **10.63 to 6.38 mm** (`tasks.kit.CUBE_GRASP_CLEARANCE`) — and at the **29.76 Pa s** a sheet that carries an
    object states, those two heights read **0.69** and **0.71 mm** and the whole turn at most **1.08 deg**, so what the
    height moves is where the pads hold the object and not how well the gel holds it (both arms and the seven-height
    sweep are in `tasks.kit`). The bound is a *palm* bound and not a statement that a patch above the mass is wrong:
    for a tall object the same reading is what loads the palm, the 90 mm proxy cylinder cannot be reached that way at
    all, and the 48 mm arm that tries loads the palm in **8 of 8** cycles at **103.2-307.8 N** where the **81.17 mm**
    this task now derives for that object — its own top bite — reads **0 of 8** and **0.0 N**
    (:func:`top_grasp_palm_clearance` carries the pair).

    Returns:
        The maximum object height [m].
    """
    top, bottom = FRANKA_PAD_FACE_BELOW_TOOL
    return 2.0 * (FRANKA_PAD_FACE_MID - FRANKA_PALM_LOWEST_BELOW_TOOL)

def top_grasp_patch(tool_height: float) -> tuple[float, float]:
    """Returns the pads' contact span about the object's centre of mass for a top grasp at ``tool_height`` [m].

    Args:
        tool_height: Height of the tool point above the object's centre of mass [m].

    Returns:
        ``(low, high)``, the face's lowest and highest points relative to the centre of mass [m]. The patch straddles
        the centre of mass when ``low <= 0 <= high``.
    """
    top, bottom = FRANKA_PAD_FACE_BELOW_TOOL
    return tool_height - bottom, tool_height - top


def top_grasp_palm_clearance(tool_height: float, half_height: float) -> float:
    """Returns how far the palm's underside clears the object's top face for a top grasp [m].

    Negative means the palm is *inside* the object, which no jaw sensor can see: it renders as both jaws reading 0.0 N
    while the object is driven down, and it is measured — over the eight pinned layouts
    ``tools/diag_grasp.py --cup-spawn-mode proxy --repeat 8 --noise 0.030 --seed 7`` samples, the proxy cylinder at a
    **48 mm** tool height loads the palm in **8 of 8** cycles at **103.2-307.8 N** and never lets the close finish
    (the fingers are still closing at the end of the lift in **0 of 8**), where the **81.17 mm** the task now derives
    for that object is **0 of 8** and **0.0 N**. The three heights that object has been grasped at all *place* it in
    **8 of 8**, so what this field moves here is a collision the jaw sensors cannot see and not a score; the **2 of 8**
    this docstring used to quote for the **55 mm** the config then shipped, and the **5** it quoted at 48 mm, do not
    reproduce on the shipped code — the same eight layouts read **3 of 8** of palm contact there (`docs/04-hardware`
    §5.4, and `tests/tasks/test_move_cup_mode_geometry.py` for the geometry the three heights differ by).

    Args:
        tool_height: Height of the tool point above the object's centre of mass [m].
        half_height: Half the object's height [m].

    Returns:
        Clearance above the object's top [m]; negative is a collision.
    """
    return tool_height - FRANKA_PALM_LOWEST_BELOW_TOOL - half_height
