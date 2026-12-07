"""The cup family's object choice: which shape the three ``cup_<colour>`` slots hold, and the size that shape has.

The mode is the one statement every quantity in this family is resolved *through* rather than carried beside, so a
caller cannot thread the wrong size into a grasp the mode derived. What the choice is about, and why the box modes are
three named objects rather than one object with a size field, is the module docstring of :mod:`tasks.move_cup.assets`.
"""

from __future__ import annotations

from enum import StrEnum

from sensetwin.sensors.tactile.contact import FINGER_BODIES
from sensetwin.envs.kit import BAR_SIZE, CUBE_SIZE, DIE_SIDE, OBJECT_DENSITY


CUP_COLORS: tuple[str, ...] = ("yellow", "green", "blue")
"""Cup names, in collection order. Mirrors the reference task."""

CUP_ASSET_NAMES: tuple[str, ...] = tuple(f"cup_{color}" for color in CUP_COLORS)
"""Scene asset name of each cup. The index in this tuple is the *slot* the MDP selects by."""

HYDROELASTIC_BODIES: tuple[str, ...] = (*FINGER_BODIES, *CUP_ASSET_NAMES)
"""The bodies whose colliders take Newton's hydroelastic contact model, as body-label substrings.

Exactly the two pads and the three objects, and **nothing else, deliberately**. Newton takes the hydroelastic path only
for a pair whose *both* shapes are flagged, so this list is a list of contact pairs: it turns the pad-object pair
compliant and leaves every other pair in the scene — object-table, object-arm, pad-table — on the point-contact path it
has always been on. That is what makes the grasp's interface a controlled change rather than a new scene: the only
number that can move is the one the change is about.

The pad's own hull is included rather than a pad *shape* being added, because the geometry is already right: the
finger's collision hull has a flat inner face 17.4 x 17.6 mm across, so what was missing was the contact model, not
the pad.
"""

CONTACT_DIMENSION_BODIES: tuple[str, ...] = CUP_ASSET_NAMES
"""The bodies whose colliders get a full contact dimension (``condim=6``), as body-label substrings.

**The objects alone, and deliberately not :data:`HYDROELASTIC_BODIES`.** Newton resolves a pair's contact dimension as
the **maximum** of the two shapes' (``contact_params``, equal-priority branch), so flagging the objects is enough to
widen every contact a rotation can happen in — object-pad, object-table and object-object — while the pads and the arm
keep MuJoCo's default of 3. That is not a saving for its own sake: each extra dimension is an extra constraint row
against a fixed ``njmax``, a hydroelastic pad-object pair writes a contact per pressure facet, and spending rows on
pad-table and pad-arm contacts that no measurement in this project touches is how a grasp comes to lose contacts to a
budget rather than to physics.

The *objects* are also the only bodies in the scene that rotate: the pads are prismatic joints on a stiff servo, and
every rotation this feature is about is the object pivoting between them or on the table.
"""

CUP_BASE_XY: dict[str, tuple[float, float]] = {
    "yellow": (0.36, 0.00),
    "green": (0.48, 0.00),
    "blue": (0.60, 0.00),
}
"""Nominal cup positions on the table [m], in the robot base frame. Mirrors the reference layout."""

CUP_HEIGHT: float = 0.09
"""Cup *proxy* height [m]: a procedural cylinder of this height, centred on its origin."""

CUP_RADIUS: float = 0.030
"""Cup *proxy* radius [m]."""

ROD_RADIUS: float = 0.0125
"""Radius of the **rod** [m]: a 25 mm cylinder, standing, so the pads take their bite along a **line**.

A pad's face and a cylinder's surface meet along one line, and every consequence here is that line rather than a size:

* **what the press looks like.** A box presents a *plane*, so a pad's whole face reads one press; a cylinder presents a
  surface that falls away from the pad in every direction but the line, so the press is a **band** whose width is the
  contact's own — which is the rod's shape, seen.
* **why it is not a smaller box.** A box narrower than the gel's face gives the gel's free overhang a **corner** to wedge
  against, and a 25 mm box is squeezed out of the pads before it is pressed at all
  (`tasks.kit.BAR_SIZE` and `docs/sensors_and_calibration.md` have that measurement). A cylinder of the same 25 mm offers a curve
  instead: the gel that flows out of the contact has to push the rod *up* its own surface to eject it.
"""

ROD_HEIGHT: float = 0.060
"""Height of the **rod** [m]: 60 mm, the bar's own, so that the pads' 17.56 mm face is well inside it.

Above :func:`tasks.move_cup.assets.top_grasp_straddles_mass`'s bound the pads could not straddle the rod's own mass; at
60 mm they can (:data:`hardware.robots.franka.FRANKA_PAD_FACE_MID`'s 44.95 mm window sits on its middle), and the rod's
top stands where the bar's does relative to the gel's face.
"""

CUP_DENSITY: float = OBJECT_DENSITY
"""Cup density [kg/m^3] — the reference spawns its cups with this density, so masses match.

The cup family's name for :data:`tasks.kit.OBJECT_DENSITY`, which every procedural object in the scene is spawned
with.
"""


class CupSpawnMode(StrEnum):
    """How objects are spawned.

    The name is the task's, not the object's: every mode produces ``cup_<colour>`` assets, because the MDP, the success
    predicate and the scene naming address them by slot. What changes is the *shape*, and with it the grasp.
    """

    CUBE = "cube"
    """A 60 mm cube (:data:`CUBE_SIDE`): vertical, parallel, flat faces, no wall and no taper."""

    DIE = "die"
    """A **25 mm** cube (:data:`DIE_SIDE`): the same solid as :attr:`CUBE`, at the size a pad's gel face still lands on
    one face of it whole."""

    BAR = "bar"
    """A **25 x 25 x 60 mm** bar (:data:`BAR_SIZE`): the same solid again, tall enough that the gel's face has an object
    under all of it and its own lower edge is out of the gel."""

    ROD = "rod"
    """A **25 mm x 60 mm** standing cylinder (:data:`ROD_RADIUS`, :data:`ROD_HEIGHT`): the same solid as a **line**.

    The one mode whose object a pad touches along a line rather than a face, and the reason it is here rather than a
    fourth box: a box narrower than the gel's face has a corner for the gel's overhang to wedge against, and it is
    squeezed out of the grip before it is pressed. A cylinder of the same width presents a curve instead.
    """

    PROXY = "proxy"
    """Procedural cylinder proxies: no USD, no network, no cached asset."""

    USD = "usd"
    """The reference project's cup meshes, from the local asset cache."""


BOX_MODES: tuple[CupSpawnMode, ...] = (CupSpawnMode.CUBE, CupSpawnMode.DIE, CupSpawnMode.BAR)
"""The modes that spawn a box [-]: one solid and one grip, at three shapes."""


SOLID_MODES: tuple[CupSpawnMode, ...] = (*BOX_MODES, CupSpawnMode.ROD)
"""The modes whose object is a **solid** rather than a shell [-]: the pads press it by :data:`GRASP_INTERFERENCE_SOLID`.

A different question from :data:`BOX_MODES`, which is about the *spawner*: the rod is a cylinder and a solid at once, so
the code that asks "what is its radius / how hard may a pad press it" reads this one and the code that asks "what are its
edge lengths" reads that one.
"""


def as_spawn_mode(mode: CupSpawnMode | str) -> CupSpawnMode:
    """Returns a spawn mode from either spelling of it: the enum, or the name a config field carries [-].

    **The task's own field is a string**, because a config class carries names, so every helper here that takes a mode
    is reachable with one — and the two spellings are *not* interchangeable where a helper compares identity. Measured:
    a `"die"` that reached :func:`cup_box_size` matched neither :attr:`CupSpawnMode.DIE` nor
    :attr:`CupSpawnMode.BAR` and fell through to the benchmark cube, answering a **60 mm** box for a **25 mm** one,
    silently and with no error to catch — the same class of wrong object this module's three box modes exist to keep
    apart. A name is a mode and a mode is a name, so the coercion is a function rather than a line remembered at each
    call site, and it is the first line of every helper that reads one.

    Args:
        mode: A :class:`CupSpawnMode`, or the string it is named by.

    Returns:
        The mode.

    Raises:
        ValueError: If the string is not one of :class:`CupSpawnMode`'s names, which is the same refusal
            :class:`CupSpawnMode` itself makes.
    """
    return mode if isinstance(mode, CupSpawnMode) else CupSpawnMode(mode)


def cup_rod_size(mode: CupSpawnMode) -> tuple[float, float] | None:
    """Returns the **rod's** own ``(radius, height)`` for a mode [m], or ``None`` for a mode that spawns no cylinder.

    :func:`cup_box_size`'s counterpart and the same rule: a named object is resolved *through* the mode rather than
    carried beside it, so a caller cannot thread the wrong size into a grasp the mode derived.
    """
    mode = as_spawn_mode(mode)
    if mode is CupSpawnMode.ROD:
        return (ROD_RADIUS, ROD_HEIGHT)
    return None


def cup_box_size(mode: CupSpawnMode) -> tuple[float, float, float]:
    """Returns the ``(x, y, z)`` edge lengths of the box a mode spawns [m].

    The one statement separating :attr:`~CupSpawnMode.CUBE`, :attr:`~CupSpawnMode.DIE` and :attr:`~CupSpawnMode.BAR`, and
    the reason those are three named objects rather than one object with a size field: every quantity this family derives
    — the spawn height, the grip width, the grasp height — is already resolved *through the mode*, so a size carried
    beside the mode would be a number a caller could forget to thread. That is the same class of silent error as the two
    origin conventions :func:`cup_origin_to_top` exists to prevent, and the remedy is the same one.

    A box and its dimensions travel together for a second reason here: :mod:`tasks.kit`'s helpers read one dimension each
    out of this tuple — the height for every vertical quantity, and the width across the closing axis for the radius —
    so a caller passing a bare edge length would be right for one of the three shapes and wrong for the others.

    Args:
        mode: How objects are spawned.

    Returns:
        ``(x, y, z)`` edge lengths [m]; the cube's own for a mode that spawns no box, since only them are read.
    """
    mode = as_spawn_mode(mode)
    if mode is CupSpawnMode.DIE:
        return (DIE_SIDE, DIE_SIDE, DIE_SIDE)
    if mode is CupSpawnMode.BAR:
        return BAR_SIZE
    return CUBE_SIZE
