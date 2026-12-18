"""Measured RealSense, GelSight / XenseWS, and workbench pose constants.

The values here are the calibration data the presets are built from, not
preset behaviour. They are copied verbatim from the hand-eye calibration of
the real laboratory Franka Research 3 (FR3) + Robotiq 2F-85 workbench: the
fixed third-person D435i (S/N 348522071103, 50 mm baseline), the bolted wrist
D405 (S/N 352122270991, 18 mm baseline), and the two optical tactile pads.
"""

from __future__ import annotations

import math

REALSENSE_D405_FOV_DEG: float = 78.44138513493579
REALSENSE_D435I_FOV_DEG: float = 55.50194183696938
# Backward-compatible alias: the lab's fixed camera is a D435i.
REALSENSE_D455_FOV_DEG: float = REALSENSE_D435I_FOV_DEG

ROBOTIQ_BASE_BIND: str = "Robot/gripper/Geometry/base_mount/base"
ALOHA_BASE_BIND: str = "Robot/aloha_gripper_base"
PANDA_HAND_BIND: str = "Robot/panda_hand"

# Third-person "相机勿动!!" D435i clamped at the front-right corner.
LAB_REAL2SIM_SCENE_EYE: tuple[float, float, float] = (
    0.9203662924871667,
    0.38560764287436067,
    0.1840949784484737,
)
LAB_REAL2SIM_SCENE_LOOKAT: tuple[float, float, float] = (
    0.06916516866358258,
    -0.07487602936313204,
    -0.06772129267819746,
)
LAB_REAL2SIM_SCENE_UP: tuple[float, float, float] = (
    -0.2515042965244012,
    -0.0632387073744971,
    0.9657879967774341,
)

# Wrist D405 bolted to the Robotiq `base` frame. The pads sit at
# y = -0.0493 m and y = +0.0493 m, and the flange yaw is -45 deg.
LAB_REAL2SIM_WRIST_EYE: tuple[float, float, float] = (
    0.07913750489704971,
    0.0003883348554846733,
    0.06914666302052748,
)
LAB_REAL2SIM_WRIST_LOOKAT: tuple[float, float, float] = (
    -0.018387519436196008,
    0.008256515168493968,
    0.24357992271067014,
)
LAB_REAL2SIM_WRIST_UP: tuple[float, float, float] = (
    0.8674422640029016,
    -0.09124373315811357,
    0.489099684291606,
)

# Official ALOHA 2 D405 wrist mount in the `aloha_gripper_base` frame.
ALOHA_WRIST_EYE: tuple[float, float, float] = (0.0, -0.078, 0.011)
ALOHA_WRIST_LOOKAT: tuple[float, float, float] = (0.0, -0.006, 0.118)
ALOHA_WRIST_UP: tuple[float, float, float] = (0.0, -0.8295, 0.5585)
ALOHA_SCENE_EYE: tuple[float, float, float] = (1.30, 0.0, 0.56)
ALOHA_SCENE_LOOKAT: tuple[float, float, float] = (0.44, 0.0, 0.10)
ALOHA_SCENE_UP: tuple[float, float, float] = (0.0, 0.0, 1.0)
ALOHA_SCENE_FOV_DEG: float = 50.0

# Measured Franka Panda Hand mount; the wrist body clears the palm at 57.4 mm.
PANDA_WRIST_EYE: tuple[float, float, float] = (0.052, 0.0, 0.012)
PANDA_WRIST_LOOKAT: tuple[float, float, float] = (0.0, 0.0, 0.160)
PANDA_WRIST_UP: tuple[float, float, float] = (-1.0, 0.0, 0.0)

# Secondary side tripod used by collection recordings.
SECOND_SCENE_EYE: tuple[float, float, float] = (1.18, -0.44, 0.56)
SECOND_SCENE_LOOKAT: tuple[float, float, float] = (0.46, 0.0, 0.10)
SECOND_SCENE_UP: tuple[float, float, float] = (0.0, 0.0, 1.0)
SECOND_SCENE_FOV_DEG: float = 46.0

# sin(45 deg), shared by the pad orientations.
S45: float = math.sqrt(0.5)

# XenseWS units are serialised left/right; GelSight Mini has no serial.
XENSE_SERIAL: dict[bool, str] = {True: "OG000846", False: "OG001512"}
PAD_ASSET_BY_XENSE: dict[bool, str] = {
    True: "xense_ws_pad_lattice",
    False: "gelsight_mini_pad_lattice",
}
# Physical optical face width, used to derive pixel_size from the grid width.
PAD_FACE_WIDTH_M: dict[bool, float] = {True: 0.016164, False: 0.01888}
