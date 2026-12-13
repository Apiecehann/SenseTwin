"""Concrete hardware & loopback adapters for Franka FR3, Flexiv Rizon, and Bimanual ALOHA 2."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

from real_world.rotation import rotvec_to_matrix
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
    supports_cartesian_eef: bool = True
    gripper_max_width_m: float = 0.085


EMBODIMENT_SPECS: dict[str, EmbodimentSpec] = {
    "franka": EmbodimentSpec(
        name="franka",
        joint_dim=7,
        action_dim=8,
        default_hz=30.0,
        default_tactile_pads=("pad_left", "pad_right"),
        description="Franka Emika Panda / FR3 (7-DoF) + Robotiq 2F-85 / Franka Hand",
        supports_cartesian_eef=True,
        gripper_max_width_m=0.085,
    ),
    "flexiv": EmbodimentSpec(
        name="flexiv",
        joint_dim=7,
        action_dim=8,
        default_hz=30.0,
        default_tactile_pads=("pad_left", "pad_right"),
        description="Flexiv Rizon 4 / 4s (7-DoF) + Flexiv Grav / Robotiq 2F-85",
        supports_cartesian_eef=True,
        gripper_max_width_m=0.085,
    ),
    "aloha2": EmbodimentSpec(
        name="aloha2",
        joint_dim=13,  # 13 + 1 gripper_width scalar -> 14-channel bimanual state [L6+Lgrip, R6+Rgrip]
        action_dim=14,
        default_hz=30.0,
        default_tactile_pads=("pad_left", "pad_right"),
        description="Bimanual ALOHA 2 (Dual 6-DoF ViperX 300S + Dual Parallel Grippers)",
        supports_cartesian_eef=False,
        gripper_max_width_m=0.072,
    ),
    "piper_neote": EmbodimentSpec(
        name="piper_neote",
        joint_dim=13,  # 13 + 1 gripper_width scalar -> 14-channel bimanual state [L6+Lgrip, R6+Rgrip]
        action_dim=14,
        default_hz=30.0,
        default_tactile_pads=("left_pad_left", "left_pad_right", "right_pad_left", "right_pad_right"),
        description="Twin26 Bimanual AgileX PiPER (Dual 6-DoF + Dual Grippers) + Quad NeoteAI Optical Tactile",
        supports_cartesian_eef=False,
        gripper_max_width_m=0.072,
    ),
}


def _default_ee_pose() -> np.ndarray:
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [0.45, 0.0, 0.35]
    return pose


def _symmetric_to_width_m(command: float, max_width_m: float) -> float:
    frac = 0.5 * (float(np.clip(command, -1.0, 1.0)) + 1.0)
    return float(max_width_m) * frac


class FrankaRealArm:
    """Physical Franka FR3 / Panda arm controller (Deoxys / ROS2 hook or dry-run loopback)."""

    HOME_Q = np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741], dtype=np.float32)

    def __init__(
        self,
        robot_ip: str = "",
        *,
        gripper_max_width_m: float = 0.085,
        dry_run: bool = False,
        send_hook: Callable[[np.ndarray], None] | None = None,
        cartesian_hook: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.robot_ip = robot_ip
        self.gripper_max_width_m = float(gripper_max_width_m)
        self.dry_run = dry_run
        self._send_hook = send_hook
        self._cartesian_hook = cartesian_hook
        self._q = self.HOME_Q.copy()
        self._grip = 0.5 * self.gripper_max_width_m
        self._ee_pose = _default_ee_pose()
        self.last_command: np.ndarray | None = None
        self.last_cartesian_delta: np.ndarray | None = None

    def read_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        return self._q.copy(), float(self._grip), self._ee_pose.copy()

    def send_action(self, target_positions: np.ndarray) -> np.ndarray:
        cmd = np.asarray(target_positions, dtype=np.float32).ravel()
        if cmd.size != 8 or not np.all(np.isfinite(cmd)):
            raise ValueError(f"Franka joint command must be finite 8D [q0..q6, grip]; got shape {cmd.shape}")
        self.last_command = cmd.copy()
        if self._send_hook is not None:
            self._send_hook(cmd)
        elif self.dry_run:
            self._q = 0.7 * self._q + 0.3 * cmd[:7]
            self._grip = _symmetric_to_width_m(float(cmd[7]), self.gripper_max_width_m)
        return cmd.copy()

    def send_cartesian_delta(self, delta_action: np.ndarray) -> np.ndarray:
        cmd = np.asarray(delta_action, dtype=np.float32).ravel()
        if cmd.size != 7 or not np.all(np.isfinite(cmd)):
            raise ValueError(f"Cartesian delta command must be finite 7D; got shape {cmd.shape}")
        self.last_cartesian_delta = cmd.copy()
        self.last_command = cmd.copy()
        if self._cartesian_hook is not None:
            self._cartesian_hook(cmd)
        elif self.dry_run:
            self._ee_pose[:3, 3] += cmd[:3]
            self._ee_pose[:3, :3] = rotvec_to_matrix(cmd[3:6]) @ self._ee_pose[:3, :3]
            self._grip = _symmetric_to_width_m(float(cmd[6]), self.gripper_max_width_m)
        return cmd.copy()


class FlexivRizonRealArm:
    """Physical Flexiv Rizon 4 / 4s arm controller (`flexivrdk` hook or dry-run loopback)."""

    HOME_Q = np.array([0.0, -0.698, 0.0, 1.571, 0.0, 0.698, 0.0], dtype=np.float32)

    def __init__(
        self,
        robot_sn: str = "",
        *,
        gripper_max_width_m: float = 0.085,
        dry_run: bool = False,
        send_hook: Callable[[np.ndarray], None] | None = None,
        cartesian_hook: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.robot_sn = robot_sn
        self.gripper_max_width_m = float(gripper_max_width_m)
        self.dry_run = dry_run
        self._send_hook = send_hook
        self._cartesian_hook = cartesian_hook
        self._q = self.HOME_Q.copy()
        self._grip = 0.5 * self.gripper_max_width_m
        self._ee_pose = _default_ee_pose()
        self.last_command: np.ndarray | None = None
        self.last_cartesian_delta: np.ndarray | None = None

    def read_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        return self._q.copy(), float(self._grip), self._ee_pose.copy()

    def send_action(self, target_positions: np.ndarray) -> None:
        cmd = np.asarray(target_positions, dtype=np.float32).ravel()
        if cmd.size != 8 or not np.all(np.isfinite(cmd)):
            raise ValueError(f"Flexiv joint command must be finite 8D [q0..q6, grip]; got shape {cmd.shape}")
        self.last_command = cmd.copy()
        if self._send_hook is not None:
            self._send_hook(cmd)
        elif self.dry_run:
            self._q = 0.7 * self._q + 0.3 * cmd[:7]
            self._grip = _symmetric_to_width_m(float(cmd[7]), self.gripper_max_width_m)

    def send_cartesian_delta(self, delta_action: np.ndarray) -> None:
        cmd = np.asarray(delta_action, dtype=np.float32).ravel()
        if cmd.size != 7 or not np.all(np.isfinite(cmd)):
            raise ValueError(f"Cartesian delta command must be finite 7D; got shape {cmd.shape}")
        self.last_cartesian_delta = cmd.copy()
        self.last_command = cmd.copy()
        if self._cartesian_hook is not None:
            self._cartesian_hook(cmd)
        elif self.dry_run:
            self._ee_pose[:3, 3] += cmd[:3]
            self._ee_pose[:3, :3] = rotvec_to_matrix(cmd[3:6]) @ self._ee_pose[:3, :3]
            self._grip = _symmetric_to_width_m(float(cmd[6]), self.gripper_max_width_m)


class BimanualAloha2RealArm:
    """Physical Bimanual ALOHA 2 ViperX 300S controller (Dynamixel / Interbotix hook or dry-run loopback)."""

    SINGLE_HOME = np.array([0.0, -0.96, 1.16, 0.0, -0.30, 0.0], dtype=np.float32)

    def __init__(
        self,
        *,
        gripper_max_width_m: float = 0.072,
        dry_run: bool = False,
        send_hook: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.gripper_max_width_m = float(gripper_max_width_m)
        self.dry_run = dry_run
        self._send_hook = send_hook
        # 14-channel bimanual state: [L_q(6), L_grip(1), R_q(6)] + R_grip(1) via gripper_width
        self._q = np.concatenate(
            [self.SINGLE_HOME, np.array([0.036], dtype=np.float32), self.SINGLE_HOME]
        ).astype(np.float32)
        self._right_grip = 0.036
        self.last_command: np.ndarray | None = None

    def read_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        return self._q.copy(), float(self._right_grip), np.eye(4, dtype=np.float32)

    def send_action(self, target_positions: np.ndarray) -> None:
        cmd = np.asarray(target_positions, dtype=np.float32).ravel()
        if cmd.size != 14 or not np.all(np.isfinite(cmd)):
            raise ValueError(f"ALOHA 2 joint command must be finite 14D; got shape {cmd.shape}")
        self.last_command = cmd.copy()
        if self._send_hook is not None:
            self._send_hook(cmd)
        elif self.dry_run:
            self._q[:6] = 0.7 * self._q[:6] + 0.3 * cmd[:6]
            self._q[6] = _symmetric_to_width_m(float(cmd[6]), self.gripper_max_width_m)
            self._q[7:13] = 0.7 * self._q[7:13] + 0.3 * cmd[7:13]
            self._right_grip = _symmetric_to_width_m(float(cmd[13]), self.gripper_max_width_m)


class BimanualPiperNeoteRealArm(BimanualAloha2RealArm):
    """Physical Twin26 Bimanual AgileX PiPER + Quad NeoteAI controller using direct jaw width in meters `[0, 0.072]`."""

    def send_action(self, target_positions: np.ndarray) -> np.ndarray:
        cmd = np.asarray(target_positions, dtype=np.float32).ravel().copy()
        if cmd.size != 14 or not np.all(np.isfinite(cmd)):
            raise ValueError(f"PiPER bimanual command must be finite 14D [L6+Lgrip_m, R6+Rgrip_m]; got shape {cmd.shape}")
        tol = 1e-4
        for g_idx, side in ((6, "left"), (13, "right")):
            g_val = float(cmd[g_idx])
            if g_val < -tol or g_val > self.gripper_max_width_m + tol:
                raise ValueError(
                    f"PiPER {side} gripper command cmd[{g_idx}]={g_val:.5f} m out of physical meter range "
                    f"[0.0, {self.gripper_max_width_m:.3f}] m"
                )
            cmd[g_idx] = float(np.clip(g_val, 0.0, self.gripper_max_width_m))
        self.last_command = cmd.copy()
        if self._send_hook is not None:
            self._send_hook(cmd)
        elif self.dry_run:
            self._q[:6] = 0.7 * self._q[:6] + 0.3 * cmd[:6]
            self._q[6] = float(cmd[6])
            self._q[7:13] = 0.7 * self._q[7:13] + 0.3 * cmd[7:13]
            self._right_grip = float(cmd[13])
        return cmd.copy()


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
    """Create a loopback arm, optionally checking the expected joint-state width."""
    key = embodiment.lower()
    norm_key = "aloha2" if key == "aloha" else ("piper_neote" if key == "piper" else key)
    spec = EMBODIMENT_SPECS.get(norm_key)
    if spec is not None and state_dim is not None and state_dim != spec.joint_dim + 1:
        raise ValueError(f"{embodiment} provides {spec.joint_dim + 1}D joint state, got {state_dim}D")
    if norm_key == "franka":
        return FrankaRealArm(dry_run=True)
    if norm_key == "flexiv":
        return FlexivRizonRealArm(dry_run=True)
    if norm_key == "aloha2":
        return BimanualAloha2RealArm(dry_run=True)
    if norm_key == "piper_neote":
        return BimanualPiperNeoteRealArm(dry_run=True)
    raise ValueError(f"Unknown embodiment {embodiment!r}; expected one of {sorted(EMBODIMENT_SPECS)}")


def validate_policy_for_embodiment(
    *,
    embodiment: str,
    space: str,
    representation: str,
    obs_dim: int,
    action_dim: int,
    state_group: str = "policy",
    action_names: tuple[str, ...] | list[str] = (),
) -> str | None:
    """Return an explicit human-readable rejection reason if a policy contract is incompatible with `embodiment`."""
    spec = EMBODIMENT_SPECS.get(embodiment.lower())
    if spec is None:
        return f"unknown embodiment {embodiment!r}"

    if space == "ee":
        if not spec.supports_cartesian_eef:
            return (
                f"Cartesian EEF space is not supported on embodiment {embodiment!r} "
                "because it has no single-arm Cartesian-delta command"
            )
        if representation == "delta":
            if action_dim != 7:
                return f"real-world Cartesian delta_eef requires 7D actions [dx,dy,dz,drx,dry,drz,grip]; got {action_dim}D"
        elif representation == "absolute":
            if action_dim != 8:
                return (
                    f"real-world Cartesian absolute EEF requires 8D actions "
                    f"[x,y,z,qx,qy,qz,qw,grip]; got {action_dim}D"
                )
        else:
            return f"real-world Cartesian space requires representation='delta' or 'absolute'; got {representation!r}"
        if obs_dim not in (8, 10):
            return f"real-world EEF policy requires 8D (quat_xyzw) or 10D (rot6d) state; got {obs_dim}D"
        return None

    if space != "joint":
        return f"unsupported policy action space {space!r}"
    if representation != "absolute":
        return f"real-world joint execution requires decoded absolute joint targets; got {representation!r}"
    if action_dim != spec.action_dim:
        return (
            f"embodiment {embodiment!r} requires {spec.action_dim}D joint actions, "
            f"but checkpoint declares {action_dim}D"
        )
    expected_state_dim = spec.joint_dim + 1
    if state_group not in ("policy", "") or obs_dim != expected_state_dim:
        return (
            f"embodiment {embodiment!r} provides {expected_state_dim}D real proprioception "
            f"(group='policy'), incompatible with checkpoint state ({obs_dim}D, group={state_group!r})"
        )
    if action_names:
        names = tuple(str(n) for n in action_names)
        if embodiment.lower() not in ("aloha2", "piper_neote") and any(n.startswith(("left.", "right.")) for n in names):
            return f"bimanual action channels {list(names[:4])} are incompatible with single-arm {embodiment!r}"
    return None
