"""Calibrated RealSense camera entries for the lab workbench.

The wrist D405 reads its mount from :mod:`robot_mounts`, so the robot family
is decided in one table rather than in each preset. The scene D435i keeps its
measured pose and is the same camera the collection scripts call.
"""

from __future__ import annotations

from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.presets.calibration import (
    LAB_REAL2SIM_SCENE_EYE,
    LAB_REAL2SIM_SCENE_LOOKAT,
    LAB_REAL2SIM_SCENE_UP,
    REALSENSE_D405_FOV_DEG,
    REALSENSE_D435I_FOV_DEG,
)
from sensetwin.sensors.presets.robot_mounts import robot_mounts
from sensetwin.sensors.vision.renderers import RENDERER_OVRTX


def realsense_d405_wrist(
    *,
    name: str = "wrist",
    robot: str = "franka_robotiq_gelsight",
    role: str = "observe",
    renderer: str = RENDERER_OVRTX,
    width: int = 640,
    height: int = 480,
    update_period: float = 0.0,
) -> SensorCfg:
    """Calibrated wrist-mounted Intel RealSense D405 RGB-D camera."""
    mount = robot_mounts(robot)
    return SensorCfg(
        name=name,
        kind="camera",
        role=role,
        renderer=renderer,
        bind=mount.wrist_bind,
        eye=mount.wrist_eye,
        lookat=mount.wrist_lookat,
        up=mount.wrist_up,
        projection="perspective",
        fov_deg=REALSENSE_D405_FOV_DEG,
        width=int(width),
        height=int(height),
        clipping_range=mount.wrist_clip,
        update_period=float(update_period),
    )


def realsense_d435i_scene(
    *,
    name: str = "scene",
    role: str = "observe",
    renderer: str = RENDERER_OVRTX,
    eye: tuple[float, float, float] = LAB_REAL2SIM_SCENE_EYE,
    lookat: tuple[float, float, float] = LAB_REAL2SIM_SCENE_LOOKAT,
    up: tuple[float, float, float] = LAB_REAL2SIM_SCENE_UP,
    fov_deg: float = REALSENSE_D435I_FOV_DEG,
    width: int = 640,
    height: int = 480,
    update_period: float = 0.0,
) -> SensorCfg:
    """Calibrated third-person D435i at the front-right corner."""
    return SensorCfg(
        name=name,
        kind="camera",
        role=role,
        renderer=renderer,
        bind="world",
        eye=eye,
        lookat=lookat,
        up=up,
        projection="perspective",
        fov_deg=float(fov_deg),
        width=int(width),
        height=int(height),
        clipping_range=(0.05, 5.0),
        update_period=float(update_period),
    )


# Backward-compatible alias: the lab's fixed camera is a D435i.
realsense_d455_scene = realsense_d435i_scene
