"""Hardware driver protocols for Franka FR3 / ALOHA 2, RealSense RGB-D, GelSight / XenseWS, and SpaceMouse."""
from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np


@runtime_checkable
class RealRobotArm(Protocol):
    """Protocol implemented by physical arm controllers (e.g. Franka Deoxys / ROS2, ALOHA Dynamixel)."""

    def read_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        """Return `(joint_pos_rad, gripper_width_m, ee_to_base_4x4)`."""
        ...

    def send_action(self, target_positions: np.ndarray) -> None:
        """Send one joint + gripper target step at control frequency (default 30 Hz)."""
        ...


@runtime_checkable
class RealCartesianArm(RealRobotArm, Protocol):
    """Extended protocol for single-EEF arms capable of bounded Cartesian delta control (`OSC_POSE`)."""

    def send_cartesian_delta(self, delta_action: np.ndarray) -> None:
        """Execute one 7D base-frame Cartesian delta `[dx_m, dy_m, dz_m, drx_rad, dry_rad, drz_rad, gripper_cmd]`."""
        ...


@runtime_checkable
class RealRGBDCamera(Protocol):
    """Protocol implemented by Intel RealSense D435i / D405 capture nodes."""

    def read_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(rgb_uint8_HxWx3, depth_float32_meters_HxW)`."""
        ...


@runtime_checkable
class RealTactileSensor(Protocol):
    """Protocol implemented by GelSight Mini or XenseWS image readers."""

    def read_tactile_rgb(self) -> np.ndarray:
        """Return one `(H, W, 3)` `uint8` RGB image; deployment wraps it once."""
        ...


@runtime_checkable
class RealTeleopDevice(Protocol):
    """Protocol implemented by 6-DoF SpaceMouse or leader-arm teleoperation input devices."""

    def read_teleop(
        self,
        *,
        ee_to_base: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str | None]:
        """Return `(delta_pos_3_m, delta_rotvec_3_rad, gripper_event)` (`'open'|'close'|None`)."""
        ...
