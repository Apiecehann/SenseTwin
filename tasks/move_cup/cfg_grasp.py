"""The grip's geometry: the radius a pad closes around, the press it stops at, and the width that follows.

Every number is a property of the object the three ``cup_<colour>`` slots hold rather than a tuning pass, and each
constant's docstring carries the measurement that fixed it. It is separate from :mod:`tasks.move_cup.cfg` because
the width is a *derivation* over those numbers and the task config is only its consumer.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tasks.kit import cube_contact_height, cube_contact_radius, cube_grasp_interference
from tasks.move_cup.assets import (
    BOX_MODES,
    CUP_RADIUS,
    GRASP_INTERFERENCE,
    SOLID_MODES,
    CupSpawnMode,
    cup_box_size,
    cup_rod_size,
)


GRIPPER_CLOSED_Q = CUP_RADIUS - GRASP_INTERFERENCE
"""Default closed endpoint of the gripper channel [m, per jaw], for the proxy cup.

Not the mechanical end stop (that is ``0``) but the **grasp width for this task's object**: the jaws are sent to where
the cup's surface is, less :data:`~tasks.move_cup.assets.GRASP_INTERFERENCE`. The channel has one closed endpoint and
it *is* the grasp width, so this is the only place the grasp force can be set.

Measured with the mechanical stop instead (``0.0``, i.e. 30 mm of interference per side on a 60 mm cup): the jaws
reached the cup, both reported load, and the cup was then extruded out along ``+x`` — from 0.601 m to 0.666 m to
0.96 m — because that is the one axis two flat plates cannot block (see ``docs/04-hardware``).

**This constant is a proxy-cup number, and the task does not use it directly when the cups are the reference ones.**
The grip width is ``radius - interference``, and the radius is a property of the object: 30 mm for the proxy cylinder,
but 34 mm at the reference cup's lip. Left at this value the reference cup would be commanded *8* mm of interference
per side rather than 4 — twice the design point, and roughly four times the grip force. ``MoveCupCfg.__post_init__``
therefore resolves the width from the spawn mode; see :func:`cup_grasp_width`.
"""
GRIPPER_CLOSE_STEP = 0.0005
"""Safety limit on how fast the commanded grasp width may fall, per control step [m].

The reference's own pacing: its ``adaptive_set_gripper`` walks the jaws closed ``default_step = 0.0005`` m per step
until contact, then ``contact_step = 0.00005`` m for the press. It is not wired into the task by default — measured on
its own it costs cup lift without improving the success rate, because a *fixed* rate cannot be both fast enough to
traverse the 14 mm to the grasp and slow enough to stop on force. The controller now ramps its own width and
chooses both rates; this constant is the value for the channel-level safety limit (``max_close_step``) that a controller
emitting step changes would want, and ``tools/diag_grasp.py --close-step`` exercises it.
"""


GRASP_HAND_CLEARANCE = 0.010
"""Clearance the hand needs above the cup's rim at the grasp [m].

The tool point is the midpoint of the two finger *origins*, which sit at the bottom of the palm, so a grasp height that
puts those origins level with the cup's rim also puts the palm's underside level with it. Measured, that is a collision:
at ``CUP_HEIGHT / 2`` exactly, the cup is driven **87 mm below the table surface and 141 mm sideways with both jaw
channels reading 0.0 N for the whole close** — the jaw-only contact sensor cannot see a hand collision, and that
blindness shows up here as a silent failure. Adding this clearance fixes it: measured on the same scene, the cup
stays within 1.7 mm of where it started and both jaws load (7.2 N and 155.4 N).

**This is a tool-point height, not the clearance it is named for.** The palm's lowest collision vertex is **7.57 mm
below** the tool point in a top-grasp pose (:data:`hardware.robots.franka.FRANKA_PALM_LOWEST_BELOW_TOOL`), so a 10 mm
constant leaves **2.43 mm** of actual gap. The name is kept because it is the requirement being expressed — the hand
has to start clear of the object — but the arithmetic is not the constant.

Forty millimetres of hand is hidden behind a millimetre-scale height, so this is worth stating as the requirement it is
rather than as a tuned number.
"""


def cup_contact_radius(mode: CupSpawnMode, approach: str = "top", side_grasp_height: float | None = None) -> float:
    """Returns the radius the pads close around, for a spawn mode **and an approach** [m].

    The two approaches do not contact the same part of the cup, and that is a property of the geometry rather than of
    tuning:

    * a **top-down** grasp uses the reference cup's **rim** radius, 34.0 mm, as a nominal closure radius.
      This approximation does not include the Franka finger collision mesh's sloping face. A bare finger can load
      the lower rim on that slope instead of its flat face; this radius alone does not guarantee the requested
      spring load. The Linux USD top-grasp limitation is recorded in README.md;
    * a **side** grasp closes at the height it approaches at, because the pads extend *along* the approach axis rather
      than below the origins. Its radius is therefore ``reference_cup_radius_at(side_grasp_height)`` — **30.6 mm** at the
      70 mm this task uses, not 34.0 mm.

    Getting this wrong is silent and it is exactly the size of the grip. Measured: with the rim's radius used for a side
    grasp, the jaws were commanded to 30.0 mm against a cup of radius 30.59 mm — **0.6 mm of interference instead of
    4.0**, so the close produced about 2 N where the criterion wants 15, and 8 of 12 episodes peaked at 1.3 N or less.
    The hand arrived correctly and simply did not press.

    A proxy cylinder has one radius at every height, so the distinction does not arise there.

    Args:
        mode: How cups are spawned.
        approach: ``"top"`` or ``"side"``; see :attr:`MoveCupCfg.grasp_approach`.
        side_grasp_height: Height above the cup's origin a side grasp closes at [m]; ignored unless the approach is
            ``"side"``. ``None`` falls back to :data:`~tasks.move_cup.assets.REFERENCE_CUP_SIDE_GRASP_HEIGHT`.

    Returns:
        The radius the pads close around [m].
    """
    from tasks.move_cup.assets import as_spawn_mode

    mode = as_spawn_mode(mode)
    if mode in BOX_MODES:
        return cube_contact_radius(cup_box_size(mode))
    rod = cup_rod_size(mode)
    if rod is not None:
        return rod[0]
    if mode is not CupSpawnMode.USD:
        return CUP_RADIUS
    from tasks.move_cup.assets import (
        REFERENCE_CUP_RIM_RADIUS,
        REFERENCE_CUP_SIDE_GRASP_HEIGHT,
        reference_cup_radius_at,
    )

    if approach == "side":
        height = REFERENCE_CUP_SIDE_GRASP_HEIGHT if side_grasp_height is None else float(side_grasp_height)
        return reference_cup_radius_at(height)
    return REFERENCE_CUP_RIM_RADIUS


def cup_contact_height(mode: CupSpawnMode, approach: str = "top", side_grasp_height: float | None = None) -> float:
    """Returns the height above the cup's base at which the pads take their bite [m].

    A top-down grasp lands on the cup's **rim** — the widest thing in the pads' 63.6 mm vertical span, and the height at
    which the cup's *inner* surface is also widest, which is what makes it the binding height for the wall; a side grasp
    closes at the height it approaches at. A proxy cylinder is uniform, so its height is nominal.

    Args:
        mode: How cups are spawned.
        approach: ``"top"`` or ``"side"``.
        side_grasp_height: Height a side grasp closes at [m]; ``None`` falls back to the reference default.

    Returns:
        Height above the cup's origin [m].
    """
    from tasks.move_cup.assets import REFERENCE_CUP_HEIGHT, REFERENCE_CUP_SIDE_GRASP_HEIGHT, as_spawn_mode

    mode = as_spawn_mode(mode)
    if mode in BOX_MODES:
        return cube_contact_height(cup_box_size(mode))
    rod = cup_rod_size(mode)
    if rod is not None:
        return 0.5 * rod[1]
    if approach == "side":
        return REFERENCE_CUP_SIDE_GRASP_HEIGHT if side_grasp_height is None else float(side_grasp_height)
    return REFERENCE_CUP_HEIGHT


def cup_grasp_interference(
    mode: CupSpawnMode, approach: str = "top", side_grasp_height: float | None = None
) -> float:
    """Returns how far past the object's outer surface each pad is commanded to stop [m].

    Normally :data:`~tasks.move_cup.assets.GRASP_INTERFERENCE` — a few millimetres, which is what bounds the grip force
    of a position-controlled gripper. **But the press cannot exceed the wall it presses on.** The reference cup is a
    shell, and a pad driven further past its outer surface than the wall is thick does not press it: the pad passes
    through and pushes on the *inner* surface from inside, which is an outward force on that side and no grip at all.

    That is not a hypothesis; it is the measured failure. The pads were commanded to ``34.00 - 4.00 = 30.00 mm`` while
    the cup's inner surface at the rim is at **30.20 mm**, so both pads were 0.2 mm through a 3.8 mm wall. The close
    ended symmetric — both jaws 9-19 N — and then, during the lift, the loading went one-sided at 24-110 N against
    0.0-0.8 N, the cup pivoted on the one pad that was still outside the wall, and it slipped. Two fixes follow from
    the geometry, and this is the honest one: keep the press inside the wall rather than hoping the pads' first contact
    stops them there. The margin covers the cup's 0.5-1 mm centring error between the pads.

    A proxy cylinder is solid, so there is no inner surface and the nominal press applies unchanged.

    Args:
        mode: How cups are spawned.
        approach: ``"top"`` or ``"side"``.
        side_grasp_height: Height a side grasp closes at [m].

    Returns:
        Interference past the outer surface [m].
    """
    from tasks.move_cup.assets import as_spawn_mode

    mode = as_spawn_mode(mode)
    if mode in SOLID_MODES:
        return cube_grasp_interference()
    if mode is not CupSpawnMode.USD:
        return GRASP_INTERFERENCE
    from tasks.move_cup.assets import GRASP_WALL_MARGIN, reference_cup_wall_thickness_at

    height = cup_contact_height(mode, approach, side_grasp_height)
    ceiling = reference_cup_wall_thickness_at(height) - GRASP_WALL_MARGIN
    return min(GRASP_INTERFERENCE, max(ceiling, 0.0))


PAD_STANDOFF_AXIS: int = 1
"""Which axis of a jaw's own frame a gel pad stands off along [-]: ``y``.

Measured rather than assumed: the left finger's collision meshes span ``-0.13 .. +26.4`` mm on that axis of their own
link frame and the right finger's are the mirror of them, so ``y`` is the closing direction and ``y = 0`` is the face a
pad is glued to. What the standoff decides is how much narrower the grip gets, which is the number below.
"""


def pad_standoff(specs: Sequence[Any]) -> float:
    """Returns how far a run's gel pads stand off the jaw faces [m], or ``0`` for a run with none.

    The pads are *inside* the jaws, so they narrow the grip: a jaw commanded to a distance ``q`` from the closing axis
    puts its pad's contact face at ``q - standoff``, and the endpoint that presses an object of radius ``R`` by ``press``
    is therefore ``R - press + standoff`` rather than ``R - press``. Left out, a run with pads presses a cup by the whole
    thickness of both pads — measured on the shipped pair, 13.85 mm of interference, which throws the cup out of the
    grasp and ends the episode.

    Args:
        specs: The run's pads, from ``SensorsCfg.pads()``.

    Returns:
        The largest standoff of any pad [m], which is also the reduction in the grasp's half-width.
    """
    best = 0.0
    for spec in specs:
        if not getattr(spec, "bind", ""):
            continue
        frame = spec.frame
        vertices = np.asarray(spec.rig().mesh.vertices, dtype=np.float64) @ frame[:3, :3].T + frame[:3, 3]
        best = max(best, float(np.abs(vertices[:, PAD_STANDOFF_AXIS]).max()))
    return best


def cup_grasp_width(
    mode: CupSpawnMode, approach: str = "top", side_grasp_height: float | None = None
) -> float:
    """Returns the gripper's closed endpoint for a cup, i.e. where the jaws are commanded to stop [m, per jaw].

    The width uses the object's nominal closure radius less the press its wall can take.
    This geometric command is not a measured contact position; the finger mesh and approach also determine load. *Which* radius that is
    depends on the approach (:func:`cup_contact_radius`) and *how far past it* depends on the wall
    (:func:`cup_grasp_interference`), and those two decisions live in those two functions.

    Args:
        mode: How cups are spawned.
        approach: ``"top"`` or ``"side"``.
        side_grasp_height: Height above the cup's origin a side grasp closes at [m].

    Returns:
        Joint position for the closed endpoint [m, per jaw].
    """
    return cup_contact_radius(mode, approach, side_grasp_height) - cup_grasp_interference(
        mode, approach, side_grasp_height
    )
