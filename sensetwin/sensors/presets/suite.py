"""The Lab-Real2Sim preset suite: calibrated entries assembled in one call.

The suite keeps the public ``lab_real2sim_entries`` signature;
``PresetOptions`` carries the caller's choices, ``_BUILDERS`` fixes the
entry order, and each builder owns one part of the suite, so adding a
sensor adds a row rather than another branch in the composition function.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.presets.calibration import (
    SECOND_SCENE_EYE,
    SECOND_SCENE_FOV_DEG,
    SECOND_SCENE_LOOKAT,
    SECOND_SCENE_UP,
)
from sensetwin.sensors.presets.cameras import (
    realsense_d405_wrist,
    realsense_d435i_scene,
)
from sensetwin.sensors.presets.robot_mounts import RobotMount, robot_mounts
from sensetwin.sensors.presets.tactile import tactile_entries
from sensetwin.sensors.vision.renderers import RENDERER_OVRTX


@dataclass(frozen=True, slots=True)
class PresetOptions:
    """One call's renderer, size, optional groups, and tactile/audio values."""

    robot: str
    renderer: str
    width: int
    height: int
    include_wrist: bool
    include_second_scene: bool
    include_tactile: bool
    include_audio: bool
    tactile_renderer: str
    tactile_cast_at: str
    tactile_gel_viscosity: float
    tactile_gel_young: float
    tactile_gel_contact_pressure: float
    tactile_width: int
    tactile_height: int
    audio_material: str
    audio_mechanism: str
    audio_prompt: str
    audio_renderer: str
    update_period: float


Builder = Callable[[PresetOptions, RobotMount], tuple[SensorCfg, ...]]


def _scene_entries(
    options: PresetOptions,
    mounts: RobotMount,
) -> tuple[SensorCfg, ...]:
    return (
        realsense_d435i_scene(
            name="scene",
            role="observe",
            renderer=options.renderer,
            eye=mounts.scene_eye,
            lookat=mounts.scene_lookat,
            up=mounts.scene_up,
            fov_deg=mounts.scene_fov,
            width=options.width,
            height=options.height,
            update_period=options.update_period,
        ),
    )


def _second_scene_entries(
    options: PresetOptions,
    _mounts: RobotMount,
) -> tuple[SensorCfg, ...]:
    return (
        realsense_d435i_scene(
            name="scene_side",
            role="record",
            renderer=options.renderer,
            eye=SECOND_SCENE_EYE,
            lookat=SECOND_SCENE_LOOKAT,
            up=SECOND_SCENE_UP,
            fov_deg=SECOND_SCENE_FOV_DEG,
            width=options.width,
            height=options.height,
            update_period=options.update_period,
        ),
    )


def _wrist_entries(
    options: PresetOptions,
    _mounts: RobotMount,
) -> tuple[SensorCfg, ...]:
    return (
        realsense_d405_wrist(
            name="wrist",
            robot=options.robot,
            role="observe",
            renderer=options.renderer,
            width=options.width,
            height=options.height,
            update_period=options.update_period,
        ),
    )


def _contact_entries(
    _options: PresetOptions,
    mounts: RobotMount,
) -> tuple[SensorCfg, ...]:
    return (
        SensorCfg(
            name="contact",
            kind="contact",
            bodies=mounts.finger_expr,
            history_length=0,
            update_period=0.0,
        ),
        SensorCfg(
            name="hand_contact",
            kind="contact",
            bodies=mounts.hand_expr,
            history_length=0,
            update_period=0.0,
        ),
    )


def _audio_entries(
    options: PresetOptions,
    _mounts: RobotMount,
) -> tuple[SensorCfg, ...]:
    return (
        SensorCfg(
            name="mic",
            kind="audio",
            microphone_model="empirical_reference",
            role="observe",
            renderer=options.audio_renderer,
            audio_material=options.audio_material,
            audio_mechanism=options.audio_mechanism,
            audio_prompt=options.audio_prompt,
            sample_rate=48000,
            update_period=options.update_period,
        ),
    )


_BUILDERS: tuple[tuple[str | None, Builder], ...] = (
    (None, _scene_entries),
    ("include_second_scene", _second_scene_entries),
    ("include_wrist", _wrist_entries),
    (None, _contact_entries),
    ("include_tactile", tactile_entries),
    ("include_audio", _audio_entries),
)


def _enabled(flag: str | None, options: PresetOptions) -> bool:
    return flag is None or getattr(options, flag)


def _ordered_entries(
    options: PresetOptions,
    mounts: RobotMount,
) -> tuple[SensorCfg, ...]:
    entries: list[SensorCfg] = []
    for flag, build in _BUILDERS:
        if _enabled(flag, options):
            entries.extend(build(options, mounts))
    return tuple(entries)


def lab_real2sim_entries(
    *,
    robot: str = "franka_robotiq_gelsight",
    renderer: str = RENDERER_OVRTX,
    width: int = 640,
    height: int = 480,
    include_wrist: bool = True,
    include_second_scene: bool = False,
    include_tactile: bool = False,
    include_audio: bool = False,
    tactile_renderer: str = "vbts",
    tactile_cast_at: str = "shapes",
    tactile_gel_viscosity: float = 8.0,
    tactile_gel_young: float = 85_000.0,
    tactile_gel_contact_pressure: float = 2.9666e7,
    tactile_width: int = 160,
    tactile_height: int = 120,
    audio_renderer: str = "pbr",
    audio_material: str = "plastic_hard_2",
    audio_mechanism: str = "impact",
    audio_prompt: str = (
        "A robotic arm manipulates objects on a matte laboratory "
        "workbench."
    ),
    update_period: float = 0.0,
) -> tuple[SensorCfg, ...]:
    """Build a complete, calibrated multimodal sensor suite in one call."""
    options = PresetOptions(
        robot=robot,
        renderer=renderer,
        width=width,
        height=height,
        include_wrist=include_wrist,
        include_second_scene=include_second_scene,
        include_tactile=include_tactile,
        include_audio=include_audio,
        tactile_renderer=tactile_renderer,
        tactile_cast_at=tactile_cast_at,
        tactile_gel_viscosity=tactile_gel_viscosity,
        tactile_gel_young=tactile_gel_young,
        tactile_gel_contact_pressure=tactile_gel_contact_pressure,
        tactile_width=tactile_width,
        tactile_height=tactile_height,
        audio_renderer=audio_renderer,
        audio_material=audio_material,
        audio_mechanism=audio_mechanism,
        audio_prompt=audio_prompt,
        update_period=update_period,
    )
    return _ordered_entries(options, robot_mounts(robot))
