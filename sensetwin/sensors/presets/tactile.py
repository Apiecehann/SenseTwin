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
_PANDA_ROT: dict[bool, Quat] = {
    True: (0.0, S45, 0.0, -S45),
    False: (0.0, -S45, 0.0, -S45),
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


def _panda_pad(_is_xense: bool, is_left: bool) -> PadMount:
    return (0.0, 0.0, 0.046), _PANDA_ROT[is_left]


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
