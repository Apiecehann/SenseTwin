"""Optical tactile pad presets: one entry per jaw, calibrated per family.

The pad asset, grid fallback, pixel scale, and mount pose are data tables, so
adding a robot family adds a row instead of another branch. Each pad is mounted
with its outer elastomer face against the finger and its optical axis into the
jaw, matching the real GelSight Mini and XenseWS hardware.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.presets.calibration import (
    PAD_ASSET_BY_XENSE,
    PAD_FACE_WIDTH_M,
    S45,
    XENSE_SERIAL,
)
from sensetwin.sensors.presets.robot_mounts import RobotMount, Vec3
from sensetwin.sensors.tactile.pad_io import read_pad

if TYPE_CHECKING:
    from sensetwin.sensors.presets.suite import PresetOptions

PAD_NAMES: tuple[tuple[str, str], ...] = (
    ("pad_left", "left"),
    ("pad_right", "right"),
)
DEFAULT_GRID: tuple[int, int] = (160, 120)
XENSE_PORTRAIT_GRID: tuple[int, int] = (120, 210)

Quat = tuple[float, float, float, float]
PadMount = tuple[Vec3, Quat]
PadFn = Callable[[bool, bool], PadMount]

_ALOHA_PAD_POS: dict[bool, Vec3] = {
    True: (0.0180, -0.0765, 0.0270),
    False: (0.0180, 0.0765, 0.0270),
}
_ALOHA_XENSE_ROT: dict[bool, Quat] = {
    True: (1.0, 0.0, 0.0, 0.0),
    False: (0.0, 1.0, 0.0, 0.0),
}
_ALOHA_SIGN: dict[bool, float] = {True: -1.0, False: 1.0}
#: The Panda pad's orientation in the finger link, as the three axes it maps.
#:
#: **The pad lies on the jaw's grip face and faces the other jaw**, which is a statement about *which* face that is.
#: Measured off `payloads/base.usda`: the jaw's collider cuboid spans link ``y`` -0.02..15.18, ``x`` +/-8.75 and ``z``
#: 37.0..53.5 mm, so its grip face is the plane ``y = 0`` and the closing axis is ``y`` — which is
#: :data:`~sensetwin.envs.kit_geometry.PAD_STANDOFF_AXIS`. The pad's own ``+z`` therefore points along link ``+y``
#: (from its contact face into its body, and from there into the jaw), its ``+x`` down the finger (link ``+z``, the
#: 24 mm side of the ``gelsight_mini_pad_lattice`` face) and its ``+y`` across the jaw (link ``+x``, the 20 mm side).
#: The right jaw's link frame is the left's turned half a turn about ``z``, so its pad maps ``x`` and ``y`` mirrored —
#: the same statement, read in the frame the placement is written in.
#:
#: A half turn about the link's ``z`` from here puts the pad's face *across* the gripper instead of on it: the gel
#: becomes a fin down the middle of the jaws, edge-on to the closing direction, which no press can reach and no
#: picture can read. It is written as two quaternions rather than as an axis and an angle because that is what
#: :class:`PadSpec` takes; ``tests/sensors/test_panda_pad_mount.py`` reads the axes back out and asserts the face.
_PANDA_ROT: dict[bool, Quat] = {
    True: (0.5, 0.5, 0.5, -0.5),
    False: (0.5, -0.5, -0.5, -0.5),
}


def _robotiq_pad(is_xense: bool, _is_left: bool) -> PadMount:
    if is_xense:
        return (0.0, -0.00660, 0.0215), (0.0, S45, S45, 0.0)
    return (0.0, -0.00660, 0.0205), (0.5, 0.5, 0.5, -0.5)


def _aloha_pad(is_xense: bool, is_left: bool) -> PadMount:
    pos = _ALOHA_PAD_POS[is_left]
    if is_xense:
        return pos, _ALOHA_XENSE_ROT[is_left]
    return pos, (S45, S45 * _ALOHA_SIGN[is_left], 0.0, 0.0)


def _panda_pad(is_xense: bool, is_left: bool) -> PadMount:
    """Returns the pad's pose in the finger link: contact face on the jaw, body back into the jaw.

    ``pos`` is the **centre of the pad's contact face**, and its ``y`` is what makes the gel stand proud of the jaw:
    the body is ``thickness`` long toward the jaw, so putting the origin ``thickness`` out of the jaw puts the
    *mounting* face on the jaw's grip face and the contact face that far into the gap. Placed at zero instead, the gel
    is buried in the jaw and the rigid collider touches the object in its place — the grasp still carries it and the
    sensor reads nothing.

    The thickness is read from the asset rather than stated: a run may glue either pad to this arm
    (``PAD_ASSET_BY_XENSE``), and the two are not the same block. The body's largest ``z`` *is* the mounting face's
    own coordinate, so negating it is the whole placement; the coat need not sit at ``z = 0``.
    """
    mesh = read_pad(PAD_ASSET_BY_XENSE[is_xense]).mesh
    return (0.0, -float(mesh.vertices[:, 2].max()), 0.046), _PANDA_ROT[is_left]


_PAD_MOUNT: dict[str, PadFn] = {
    "robotiq": _robotiq_pad,
    "aloha": _aloha_pad,
    "panda": _panda_pad,
}


def pad_mount(family: str, is_xense: bool, is_left: bool) -> PadMount:
    """Return the measured pad pose for one family, pad type, and jaw."""
    return _PAD_MOUNT[family](is_xense, is_left)


def pad_identity(is_xense: bool, is_left: bool) -> tuple[str, bool]:
    """Return the serial and clean-background flag for one pad."""
    if not is_xense:
        return "", False
    return XENSE_SERIAL[is_left], is_left


def grid_size(
    width: int,
    height: int,
    is_xense: bool,
) -> tuple[int, int]:
    """Return the pad grid, applying the XenseWS portrait fallback."""
    if is_xense and (width, height) == DEFAULT_GRID:
        return XENSE_PORTRAIT_GRID
    return width, height


def _pad_entry(
    pad_name: str,
    body: str,
    is_left: bool,
    options: PresetOptions,
    mounts: RobotMount,
    is_xense: bool,
) -> SensorCfg:
    pos, rot = pad_mount(mounts.family, is_xense, is_left)
    serial, clean_bg = pad_identity(is_xense, is_left)
    width, height = grid_size(
        options.tactile_width,
        options.tactile_height,
        is_xense,
    )
    pixel_size = PAD_FACE_WIDTH_M[is_xense] / max(width, 1)
    return SensorCfg(
        name=pad_name,
        kind="tactile",
        role="observe",
        renderer=options.tactile_renderer,
        cast_at=options.tactile_cast_at,
        bind=body,
        pad=PAD_ASSET_BY_XENSE[is_xense],
        pos=pos,
        rot=rot,
        gel_viscosity=float(options.tactile_gel_viscosity),
        gel_young=float(options.tactile_gel_young),
        gel_contact_pressure=float(
            options.tactile_gel_contact_pressure
        ),
        width=width,
        height=height,
        pixel_size=float(pixel_size),
        ray_start_level=0.008,
        depth_clip=0.0035,
        camera_level=0.028,
        optical_backend="taxim",
        xense_serial=serial,
        use_clean_bg=clean_bg,
        update_period=0.0,
    )


def tactile_entries(
    options: PresetOptions,
    mounts: RobotMount,
) -> tuple[SensorCfg, ...]:
    """Build the two optical pad entries for a robot family."""
    is_xense = "xense" in options.robot.lower()
    entries: list[SensorCfg] = []
    for pad_name, side in PAD_NAMES:
        body = getattr(mounts, f"{side}_pad_body")
        entries.append(
            _pad_entry(
                pad_name,
                body,
                side == "left",
                options,
                mounts,
                is_xense,
            )
        )
    return tuple(entries)
