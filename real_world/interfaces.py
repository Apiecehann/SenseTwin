"""Hardware driver protocols for Franka FR3 / ALOHA 2, RealSense RGB-D, and GelSight / XenseWS."""
from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np


@runtime_checkable
class RealRobotArm(Protocol):
    """Protocol implemented by physical arm controllers (e.g. Franka `franky` / ROS2, ALOHA Dynamixel)."""
    def read_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        """Return `(joint_pos_rad, gripper_width_m, ee_to_base_4x4)`."""
        ...

    def send_action(self, target_positions: np.ndarray) -> None:
        """Send one joint + gripper target step at control frequency (default 30 Hz)."""
        ...


@runtime_checkable
class RealRGBDCamera(Protocol):
    """Protocol implemented by Intel RealSense D435i / D405 capture nodes."""
    def read_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(rgb_uint8_HxWx3, depth_float32_meters_HxW)`."""
        ...


@runtime_checkable
class RealTactileSensor(Protocol):
    """Protocol implemented by GelSight Mini (`640x480`) or OpenViTac XenseWS (`400x700`) readers."""
    def read_tactile_rgb(self) -> np.ndarray:
        """Return `(H, W, 3)` `uint8` RGB tactile frame."""
        ...
