"""Concrete hardware & loopback adapters for Franka FR3, Flexiv Rizon, and Bimanual ALOHA 2."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

from real_world.specs import CameraCalibration


@dataclass(frozen=True, slots=True)
class EmbodimentSpec:
    """Physical joint/action dimensions and default sensor topology for a real robot."""

    name: str
    joint_dim: int
    action_dim: int
    default_hz: float
    default_tactile_pads: tuple[str, ...]
    description: str


EMBODIMENT_SPECS: dict[str, EmbodimentSpec] = {
    "franka": EmbodimentSpec(
        name="franka",
        joint_dim=7,
        action_dim=8,
        default_hz=30.0,
        default_tactile_pads=("pad_left", "pad_right"),
        description="Franka Emika Panda / FR3 (7-DoF) + Robotiq 2F-85 / Franka Hand",
    ),
    "flexiv": EmbodimentSpec(
        name="flexiv",
        joint_dim=7,
        action_dim=8,
        default_hz=30.0,
        default_tactile_pads=("pad_left", "pad_right"),
        description="Flexiv Rizon 4 / 4s (7-DoF) + Flexiv Grav / Robotiq 2F-85",
    ),
    "aloha2": EmbodimentSpec(
        name="aloha2",
        joint_dim=13,  # 13 + 1 gripper_width scalar -> 14-channel bimanual state [L6+Lgrip, R6+Rgrip]
        action_dim=14,
        default_hz=30.0,
        default_tactile_pads=("pad_left", "pad_right"),
        description="Bimanual ALOHA 2 (Dual 6-DoF ViperX 300S + Dual Parallel Grippers)",
    ),
}


class FrankaRealArm:
    """Physical Franka FR3 / Panda arm controller (`franky` / ROS2 hook or dry-run loopback)."""

    HOME_Q = np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741], dtype=np.float32)

    def __init__(
        self,
        robot_ip: str = "172.16.0.2",
        *,
        state_dim_override: int | None = None,
        dry_run: bool = False,
        send_hook: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.robot_ip = robot_ip
        self.dry_run = dry_run
        self._send_hook = send_hook
        q_dim = max(1, (state_dim_override - 1)) if state_dim_override is not None else 7
        self._q = np.resize(self.HOME_Q, (q_dim,)).astype(np.float32)
        self._grip = 0.04
        self.last_command: np.ndarray | None = None

    def read_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        return self._q.copy(), float(self._grip), np.eye(4, dtype=np.float32)

    def send_action(self, target_positions: np.ndarray) -> None:
        cmd = np.asarray(target_positions, dtype=np.float32).ravel()
        self.last_command = cmd.copy()
        if self._send_hook is not None:
            self._send_hook(cmd)
        elif self.dry_run:
            n = min(len(self._q), max(0, len(cmd) - 1))
            if n > 0:
                self._q[:n] = 0.7 * self._q[:n] + 0.3 * cmd[:n]
            if len(cmd) > 0:
                self._grip = float(cmd[-1])


class FlexivRizonRealArm:
    """Physical Flexiv Rizon 4 / 4s arm controller (`flexivrdk` hook or dry-run loopback)."""

    HOME_Q = np.array([0.0, -0.698, 0.0, 1.571, 0.0, 0.698, 0.0], dtype=np.float32)

    def __init__(
        self,
        robot_sn: str = "Rizon4s-062000",
        *,
        state_dim_override: int | None = None,
        dry_run: bool = False,
        send_hook: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.robot_sn = robot_sn
        self.dry_run = dry_run
        self._send_hook = send_hook
        q_dim = max(1, (state_dim_override - 1)) if state_dim_override is not None else 7
        self._q = np.resize(self.HOME_Q, (q_dim,)).astype(np.float32)
        self._grip = 0.04
        self.last_command: np.ndarray | None = None

    def read_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        return self._q.copy(), float(self._grip), np.eye(4, dtype=np.float32)

    def send_action(self, target_positions: np.ndarray) -> None:
        cmd = np.asarray(target_positions, dtype=np.float32).ravel()
        self.last_command = cmd.copy()
        if self._send_hook is not None:
            self._send_hook(cmd)
        elif self.dry_run:
            n = min(len(self._q), max(0, len(cmd) - 1))
            if n > 0:
                self._q[:n] = 0.7 * self._q[:n] + 0.3 * cmd[:n]
            if len(cmd) > 0:
                self._grip = float(cmd[-1])


class BimanualAloha2RealArm:
    """Physical Bimanual ALOHA 2 ViperX 300S controller (Dynamixel / Interbotix hook or dry-run loopback)."""

    SINGLE_HOME = np.array([0.0, -0.96, 1.16, 0.0, -0.30, 0.0], dtype=np.float32)

    def __init__(
        self,
        *,
        state_dim_override: int | None = None,
        dry_run: bool = False,
        send_hook: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.dry_run = dry_run
        self._send_hook = send_hook
        # Default 14-channel bimanual state: [L_q(6), L_grip(1), R_q(6)] + R_grip(1) via gripper_width
        default_13 = np.concatenate([self.SINGLE_HOME, np.array([0.036], dtype=np.float32), self.SINGLE_HOME])
        q_dim = max(1, (state_dim_override - 1)) if state_dim_override is not None else 13
        self._q = np.resize(default_13, (q_dim,)).astype(np.float32)
        self._right_grip = 0.036
        self.last_command: np.ndarray | None = None

    def read_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        return self._q.copy(), float(self._right_grip), np.eye(4, dtype=np.float32)

    def send_action(self, target_positions: np.ndarray) -> None:
        cmd = np.asarray(target_positions, dtype=np.float32).ravel()
        self.last_command = cmd.copy()
        if self._send_hook is not None:
            self._send_hook(cmd)
        elif self.dry_run:
            n = min(len(self._q), max(0, len(cmd) - 1))
            if n > 0:
                self._q[:n] = 0.7 * self._q[:n] + 0.3 * cmd[:n]
            if len(cmd) > 0:
                self._right_grip = float(cmd[-1])


class MockRGBDCamera:
    """Deterministic RGB-D camera source for dry-run verification when physical RealSense is absent."""

    def __init__(self, height: int = 240, width: int = 320, depth_m: float = 0.55) -> None:
        self.height = height
        self.width = width
        self.depth_m = depth_m

    def read_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        rgb = np.full((self.height, self.width, 3), 120, dtype=np.uint8)
        depth = np.full((self.height, self.width), self.depth_m, dtype=np.float32)
        return rgb, depth


class MockTactileSensor:
    """Deterministic optical tactile reader matching GelSight Mini (`480x640`) or XenseWS (`700x400`)."""

    def __init__(self, sensor_type: str = "gelsight") -> None:
        self.hw = (700, 400) if sensor_type == "xense" else (480, 640)

    def read_tactile_rgb(self) -> np.ndarray:
        return np.full((*self.hw, 3), 105, dtype=np.uint8)


def default_camera_calibrations(views: tuple[str, ...] = ("scene", "wrist")) -> dict[str, CameraCalibration]:
    k = np.array([[290.0, 0.0, 160.0], [0.0, 290.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 3] = [0.45, 0.0, 0.65]
    c2w[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    return {v: CameraCalibration(v, k.copy(), c2w.copy()) for v in views}


def make_dry_run_arm(embodiment: str, *, state_dim: int | None = None):
    key = embodiment.lower()
    if key == "franka":
        return FrankaRealArm(state_dim_override=state_dim, dry_run=True)
    if key == "flexiv":
        return FlexivRizonRealArm(state_dim_override=state_dim, dry_run=True)
    if key in ("aloha2", "aloha"):
        return BimanualAloha2RealArm(state_dim_override=state_dim, dry_run=True)
    raise ValueError(f"Unknown embodiment {embodiment!r}; expected one of {sorted(EMBODIMENT_SPECS)}")
