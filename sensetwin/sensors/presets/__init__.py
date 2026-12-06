"""Reusable RealSense D405 / D435i (D455 alias), GelSight / XenseWS, and
Audio sensor presets for Lab-Real2Sim.

Uses the hand-eye calibrated Real2Sim camera extrinsics and FOVs measured
from the real laboratory Franka Research 3 (FR3) + Robotiq 2F-85 workbench:

- Fixed third-person camera (`scene`): Intel RealSense D435i
  (S/N 348522071103, 50 mm baseline)
- Bolted wrist camera (`wrist`): Intel RealSense D405
  (S/N 352122270991, 18 mm baseline)

The calibrated data lives in ``calibration``; ``robot_mounts`` maps a robot
name to its mount; ``cameras``, ``tactile``, and ``suite`` build the entries.
"""

from __future__ import annotations

from sensetwin.sensors.presets.calibration import (
    LAB_REAL2SIM_SCENE_EYE,
    LAB_REAL2SIM_SCENE_LOOKAT,
    LAB_REAL2SIM_SCENE_UP,
    LAB_REAL2SIM_WRIST_EYE,
    LAB_REAL2SIM_WRIST_LOOKAT,
    LAB_REAL2SIM_WRIST_UP,
    REALSENSE_D405_FOV_DEG,
    REALSENSE_D435I_FOV_DEG,
    REALSENSE_D455_FOV_DEG,
    ROBOTIQ_BASE_BIND,
)
from sensetwin.sensors.presets.cameras import (
    realsense_d405_wrist,
    realsense_d435i_scene,
    realsense_d455_scene,
)
from sensetwin.sensors.presets.cli import (
    DEPTH_PROFILE_CHOICES,
    add_lab_sensor_args,
)
from sensetwin.sensors.presets.suite import lab_real2sim_entries

__all__ = [
    "DEPTH_PROFILE_CHOICES",
    "REALSENSE_D405_FOV_DEG",
    "REALSENSE_D435I_FOV_DEG",
    "REALSENSE_D455_FOV_DEG",
    "LAB_REAL2SIM_SCENE_EYE",
    "LAB_REAL2SIM_SCENE_LOOKAT",
    "LAB_REAL2SIM_SCENE_UP",
    "LAB_REAL2SIM_WRIST_EYE",
    "LAB_REAL2SIM_WRIST_LOOKAT",
    "LAB_REAL2SIM_WRIST_UP",
    "ROBOTIQ_BASE_BIND",
    "add_lab_sensor_args",
    "realsense_d405_wrist",
    "realsense_d435i_scene",
    "realsense_d455_scene",
    "lab_real2sim_entries",
]
