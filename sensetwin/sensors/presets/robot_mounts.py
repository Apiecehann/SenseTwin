"""Robot-family mount table: one measured calibration set per robot profile.

A preset asks this module "which mount does this robot name select" instead of
repeating substring checks in the wrist camera, the scene camera, and the pad
builders. Every calibrated number lives in
:mod:`sensetwin.sensors.presets.calibration`; this module only composes them
into the rows the builders read.
"""

from __future__ import annotations

from dataclasses import dataclass

from sensetwin.sensors.presets.calibration import (
    ALOHA_BASE_BIND,
    ALOHA_SCENE_EYE,
    ALOHA_SCENE_FOV_DEG,
    ALOHA_SCENE_LOOKAT,
    ALOHA_SCENE_UP,
    ALOHA_WRIST_EYE,
    ALOHA_WRIST_LOOKAT,
    ALOHA_WRIST_UP,
    LAB_REAL2SIM_SCENE_EYE,
    LAB_REAL2SIM_SCENE_LOOKAT,
    LAB_REAL2SIM_SCENE_UP,
    LAB_REAL2SIM_WRIST_EYE,
    LAB_REAL2SIM_WRIST_LOOKAT,
    LAB_REAL2SIM_WRIST_UP,
    PANDA_HAND_BIND,
    PANDA_WRIST_EYE,
    PANDA_WRIST_LOOKAT,
    PANDA_WRIST_UP,
    REALSENSE_D435I_FOV_DEG,
    ROBOTIQ_BASE_BIND,
)

Vec3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class RobotMount:
    """One family's calibrated wrist mount, scene pose, and body names."""

    family: str
    wrist_bind: str
    wrist_eye: Vec3
    wrist_lookat: Vec3
    wrist_up: Vec3
    wrist_clip: tuple[float, float]
    scene_eye: Vec3
    scene_lookat: Vec3
    scene_up: Vec3
    scene_fov: float
    finger_expr: str
    hand_expr: str
    left_pad_body: str
    right_pad_body: str


_ROBOTIQ = RobotMount(
    family="robotiq",
    wrist_bind=ROBOTIQ_BASE_BIND,
    wrist_eye=LAB_REAL2SIM_WRIST_EYE,
    wrist_lookat=LAB_REAL2SIM_WRIST_LOOKAT,
    wrist_up=LAB_REAL2SIM_WRIST_UP,
    wrist_clip=(0.026, 3.0),
    scene_eye=LAB_REAL2SIM_SCENE_EYE,
    scene_lookat=LAB_REAL2SIM_SCENE_LOOKAT,
    scene_up=LAB_REAL2SIM_SCENE_UP,
    scene_fov=REALSENSE_D435I_FOV_DEG,
    finger_expr="panda_.*finger",
    hand_expr="panda_hand",
    left_pad_body="left_pad",
    right_pad_body="right_pad",
)

_ALOHA = RobotMount(
    family="aloha",
    wrist_bind=ALOHA_BASE_BIND,
    wrist_eye=ALOHA_WRIST_EYE,
    wrist_lookat=ALOHA_WRIST_LOOKAT,
    wrist_up=ALOHA_WRIST_UP,
    wrist_clip=(0.010, 2.5),
    scene_eye=ALOHA_SCENE_EYE,
    scene_lookat=ALOHA_SCENE_LOOKAT,
    scene_up=ALOHA_SCENE_UP,
    scene_fov=ALOHA_SCENE_FOV_DEG,
    finger_expr="aloha_.*finger_link",
    hand_expr="aloha_gripper_base",
    left_pad_body="aloha_left_finger_link",
    right_pad_body="aloha_right_finger_link",
)

_PANDA = RobotMount(
    family="panda",
    wrist_bind=PANDA_HAND_BIND,
    wrist_eye=PANDA_WRIST_EYE,
    wrist_lookat=PANDA_WRIST_LOOKAT,
    wrist_up=PANDA_WRIST_UP,
    wrist_clip=(0.065, 2.5),
    scene_eye=LAB_REAL2SIM_SCENE_EYE,
    scene_lookat=LAB_REAL2SIM_SCENE_LOOKAT,
    scene_up=LAB_REAL2SIM_SCENE_UP,
    scene_fov=REALSENSE_D435I_FOV_DEG,
    finger_expr="panda_.*finger",
    hand_expr="panda_hand",
    left_pad_body="panda_leftfinger",
    right_pad_body="panda_rightfinger",
)


def robot_mounts(robot: str) -> RobotMount:
    """Return the mount row a robot profile name selects."""
    name = robot.lower()
    if "robotiq" in name:
        return _ROBOTIQ
    if "aloha" in name:
        return _ALOHA
    return _PANDA
