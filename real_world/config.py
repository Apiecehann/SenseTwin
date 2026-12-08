"""Declarative YAML + environment configuration for real-world hardware setups."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any
import numpy as np

from sensetwin.paths import ASSETS_DIR


def _require_finite_positive(name: str, value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value!r}")


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    """Closed-loop motion bounds and state freshness thresholds."""

    max_joint_delta_rad: float = 0.08
    max_tracking_error_rad: float = 0.15
    joint_limit_margin_rad: float = 0.01
    state_stale_after_s: float = 0.35
    sensor_stale_after_s: float = 0.35
    workspace_low_m: tuple[float, float, float] = (0.20, -0.45, 0.02)
    workspace_high_m: tuple[float, float, float] = (0.78, 0.45, 0.68)
    max_step_pos_m: float = 0.03
    max_step_rot_rad: float = 0.15

    def __post_init__(self) -> None:
        _require_finite_positive("max_joint_delta_rad", self.max_joint_delta_rad)
        _require_finite_positive("max_tracking_error_rad", self.max_tracking_error_rad)
        _require_finite_positive("state_stale_after_s", self.state_stale_after_s)
        _require_finite_positive("sensor_stale_after_s", self.sensor_stale_after_s)
        _require_finite_positive("max_step_pos_m", self.max_step_pos_m)
        _require_finite_positive("max_step_rot_rad", self.max_step_rot_rad)
        if not math.isfinite(self.joint_limit_margin_rad) or not (0.0 <= self.joint_limit_margin_rad < 0.2):
            raise ValueError(
                f"joint_limit_margin_rad must be finite in [0.0, 0.2); got {self.joint_limit_margin_rad!r}"
            )
        lo = np.asarray(self.workspace_low_m, dtype=np.float64)
        hi = np.asarray(self.workspace_high_m, dtype=np.float64)
        if lo.shape != (3,) or hi.shape != (3,) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("workspace_low_m and workspace_high_m must be finite 3-tuples")
        if np.any(lo >= hi):
            raise ValueError(
                f"workspace_low_m {self.workspace_low_m} must be strictly below workspace_high_m {self.workspace_high_m}"
            )


@dataclass(frozen=True, slots=True)
class RobotiqSerialConfig:
    """USB-RS485 Modbus-RTU settings for Robotiq 2F-85 / Hand-E grippers."""

    port: str = "auto"
    baudrate: int = 115200
    slave_id: int = 9
    timeout_s: float = 0.2
    max_width_m: float = 0.085
    open_speed: int = 200
    open_force: int = 40
    close_speed: int = 200
    close_force: int = 20
    activate_on_connect: bool = False

    def __post_init__(self) -> None:
        _require_finite_positive("robotiq.timeout_s", self.timeout_s)
        _require_finite_positive("robotiq.max_width_m", self.max_width_m)


@dataclass(frozen=True, slots=True)
class FrankaArmConfig:
    """Deoxys ZMQ + Franka Research 3 / Panda arm configuration."""

    robot_model: str = "fr3"          # "fr3" | "panda"
    robot_ip: str = ""
    nuc_ip: str = "127.0.0.1"
    arm_pub_port: int = 5555
    arm_sub_port: int = 5556
    gripper_pub_port: int = 5557
    gripper_sub_port: int = 5558
    control_hz: float = 30.0
    deoxys_root: str | None = None
    deoxys_config: str = "charmander.yml"
    joint_controller: str = "JOINT_IMPEDANCE"
    osc_action_scale_translation: float = 0.05
    osc_action_scale_rotation: float = 1.0
    osc_translation_scale_multiplier: float = 1.0
    osc_kp_translation: float = 400.0
    osc_kp_rotation: float = 400.0
    gripper_backend: str = "robotiq_usb"  # "robotiq_usb" | "deoxys_zmq" | "none"
    gripper_max_width_m: float = 0.085
    robotiq: RobotiqSerialConfig = field(default_factory=RobotiqSerialConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    def __post_init__(self) -> None:
        if self.robot_model.lower().strip() not in ("fr3", "panda"):
            raise ValueError(f"robot_model must be 'fr3' or 'panda'; got {self.robot_model!r}")
        if self.gripper_backend not in ("robotiq_usb", "deoxys_zmq", "none"):
            raise ValueError(
                f"gripper_backend must be 'robotiq_usb', 'deoxys_zmq', or 'none'; got {self.gripper_backend!r}"
            )
        _require_finite_positive("franka.control_hz", self.control_hz)
        _require_finite_positive("franka.gripper_max_width_m", self.gripper_max_width_m)
        _require_finite_positive("franka.osc_action_scale_translation", self.osc_action_scale_translation)
        _require_finite_positive("franka.osc_action_scale_rotation", self.osc_action_scale_rotation)
        _require_finite_positive("franka.osc_translation_scale_multiplier", self.osc_translation_scale_multiplier)


@dataclass(frozen=True, slots=True)
class RealSenseViewConfig:
    """Single Intel RealSense RGB-D stream configuration.

    `calibrated_in_rotated_frame`: When `rotate_180=True`, set `True` if hand-eye calibration
    was solved on already-rotated images, or `False` if calibrated on raw unrotated sensor images
    (in which case `T_cam_to_parent` is post-multiplied by `diag(-1, -1, 1, 1)`).
    """

    name: str
    serial: str
    frame: str = "base"  # "base" | "flange" | "ee"
    width: int = 640
    height: int = 480
    fps: int = 30
    rotate_180: bool = False
    calibrated_in_rotated_frame: bool = True
    enable_depth: bool = True

    def __post_init__(self) -> None:
        if self.frame not in ("base", "flange", "ee"):
            raise ValueError(f"camera {self.name!r} frame must be 'base', 'flange', or 'ee'; got {self.frame!r}")
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            raise ValueError(f"camera {self.name!r} dimensions and fps must be positive")


@dataclass(frozen=True, slots=True)
class OpticalTactileConfig:
    """Single GelSight Mini (V4L2/OpenCV) or XenseWS (`xensesdk`) optical pad configuration."""

    name: str
    backend: str = "gelsight"  # "xense" | "gelsight" | "opencv"
    serial: str = ""
    device_path: str | None = None
    output_type: str = "Rectify"
    width: int | None = None
    height: int | None = None
    fps: int | None = 30
    fourcc: str | None = None
    crop_xywh: tuple[int, int, int, int] | None = None
    rotate_degrees: int = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False


@dataclass(frozen=True, slots=True)
class TeleopConfig:
    """3Dconnexion SpaceMouse teleoperation scaling and button behavior.

    Deadbands apply to normalized `[-1, 1]` SpaceMouse axes; scaled full-stick deflection
    produces `max_pos_step_m * translation_scale` meters and `max_rot_step_rad * rotation_scale` rad.
    """

    translation_scale: float = 0.6
    rotation_scale: float = 0.4
    max_pos_step_m: float = 0.025
    max_rot_step_rad: float = 0.10
    translation_deadband: float = 0.05
    rotation_deadband: float = 0.05
    command_frame: str = "tcp_relative"  # "tcp_relative" | "base"
    hold_to_close: bool = False
    release_pause_s: float = 0.5

    def __post_init__(self) -> None:
        _require_finite_positive("teleop.max_pos_step_m", self.max_pos_step_m)
        _require_finite_positive("teleop.max_rot_step_rad", self.max_rot_step_rad)
        if not (0.0 <= self.translation_deadband < 1.0 and 0.0 <= self.rotation_deadband < 1.0):
            raise ValueError("teleop deadbands must lie in [0.0, 1.0)")


@dataclass(frozen=True, slots=True)
class RealHardwareConfig:
    """Complete hardware topology for a physical deployment or teleop station."""

    embodiment: str = "franka"
    hz: float = 30.0
    handeye_dir: Path = field(default_factory=lambda: ASSETS_DIR / "franka_fr3" / "handeye")
    image_size_wh: tuple[int, int] = (160, 120)
    tactile_size_wh: tuple[int, int] = (160, 120)
    fps_points: int = 1024
    franka: FrankaArmConfig = field(default_factory=FrankaArmConfig)
    cameras: tuple[RealSenseViewConfig, ...] = ()
    tactile_pads: tuple[OpticalTactileConfig, ...] = ()
    teleop: TeleopConfig = field(default_factory=TeleopConfig)

    def __post_init__(self) -> None:
        _require_finite_positive("hz", self.hz)


def load_hardware_config(path: str | Path) -> RealHardwareConfig:
    """Parse a real-world hardware YAML configuration with environment variable overrides."""
    import yaml

    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Hardware config {cfg_path} must be a YAML mapping")
    return hardware_config_from_dict(raw, base_dir=cfg_path.resolve().parent)


def hardware_config_from_dict(
    raw: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> RealHardwareConfig:
    """Build a validated `RealHardwareConfig` from a mapping and `SENSETWIN_*` env overrides."""
    hz = float(raw.get("hz", 30.0))
    arm_raw = dict(raw.get("franka") or raw.get("robot") or {})
    rob_raw = dict(arm_raw.pop("robotiq", None) or arm_raw.pop("robotiq_usb", None) or {})
    saf_raw = dict(arm_raw.pop("safety", None) or raw.get("safety") or {})

    if os.environ.get("SENSETWIN_ROBOTIQ_PORT"):
        rob_raw["port"] = os.environ["SENSETWIN_ROBOTIQ_PORT"]
    if os.environ.get("SENSETWIN_FRANKA_IP"):
        arm_raw["robot_ip"] = os.environ["SENSETWIN_FRANKA_IP"]
    if os.environ.get("SENSETWIN_DEOXYS_ROOT"):
        arm_raw["deoxys_root"] = os.environ["SENSETWIN_DEOXYS_ROOT"]

    safety = SafetyConfig(
        max_joint_delta_rad=float(saf_raw.get("max_joint_delta_rad", 0.08)),
        max_tracking_error_rad=float(saf_raw.get("max_tracking_error_rad", 0.15)),
        joint_limit_margin_rad=float(saf_raw.get("joint_limit_margin_rad", 0.01)),
        state_stale_after_s=float(saf_raw.get("state_stale_after_s", 0.35)),
        sensor_stale_after_s=float(saf_raw.get("sensor_stale_after_s", saf_raw.get("state_stale_after_s", 0.35))),
        workspace_low_m=_vec3(saf_raw.get("workspace_low_m", (0.20, -0.45, 0.02))),
        workspace_high_m=_vec3(saf_raw.get("workspace_high_m", (0.78, 0.45, 0.68))),
        max_step_pos_m=float(saf_raw.get("max_step_pos_m", 0.03)),
        max_step_rot_rad=float(saf_raw.get("max_step_rot_rad", 0.15)),
    )
    robotiq = RobotiqSerialConfig(
        port=str(rob_raw.get("port", rob_raw.get("serial_port", "auto"))),
        baudrate=int(rob_raw.get("baudrate", 115200)),
        slave_id=int(rob_raw.get("slave_id", 9)),
        timeout_s=float(rob_raw.get("timeout_s", 0.2)),
        max_width_m=float(rob_raw.get("max_width_m", 0.085)),
        open_speed=int(rob_raw.get("open_speed", 200)),
        open_force=int(rob_raw.get("open_force", 40)),
        close_speed=int(rob_raw.get("close_speed", 200)),
        close_force=int(rob_raw.get("close_force", 20)),
        activate_on_connect=bool(rob_raw.get("activate_on_connect", False)),
    )
    franka = FrankaArmConfig(
        robot_model=str(arm_raw.get("robot_model", "fr3")),
        robot_ip=str(arm_raw.get("robot_ip", "")),
        nuc_ip=str(arm_raw.get("nuc_ip", "127.0.0.1")),
        arm_pub_port=int(arm_raw.get("arm_pub_port", 5555)),
        arm_sub_port=int(arm_raw.get("arm_sub_port", 5556)),
        gripper_pub_port=int(arm_raw.get("gripper_pub_port", 5557)),
        gripper_sub_port=int(arm_raw.get("gripper_sub_port", 5558)),
        control_hz=float(arm_raw.get("control_hz", hz)),
        deoxys_root=arm_raw.get("deoxys_root") or None,
        deoxys_config=str(arm_raw.get("deoxys_config", "charmander.yml")),
        joint_controller=str(arm_raw.get("joint_controller", "JOINT_IMPEDANCE")),
        osc_action_scale_translation=float(arm_raw.get("osc_action_scale_translation", 0.05)),
        osc_action_scale_rotation=float(arm_raw.get("osc_action_scale_rotation", 1.0)),
        osc_translation_scale_multiplier=float(arm_raw.get("osc_translation_scale_multiplier", 1.0)),
        osc_kp_translation=float(arm_raw.get("osc_kp_translation", 400.0)),
        osc_kp_rotation=float(arm_raw.get("osc_kp_rotation", 400.0)),
        gripper_backend=str(arm_raw.get("gripper_backend", "robotiq_usb")),
        gripper_max_width_m=float(arm_raw.get("gripper_max_width_m", robotiq.max_width_m)),
        robotiq=robotiq,
        safety=safety,
    )

    cameras = _parse_cameras(raw.get("cameras") or ())
    tactile_pads = _parse_tactile(raw.get("tactile_pads") or raw.get("tactile") or ())
    tel_raw = dict(raw.get("teleop") or {})
    teleop = TeleopConfig(
        translation_scale=float(tel_raw.get("translation_scale", 0.6)),
        rotation_scale=float(tel_raw.get("rotation_scale", 0.4)),
        max_pos_step_m=float(tel_raw.get("max_pos_step_m", 0.025)),
        max_rot_step_rad=float(tel_raw.get("max_rot_step_rad", 0.10)),
        translation_deadband=float(tel_raw.get("translation_deadband", 0.05)),
        rotation_deadband=float(tel_raw.get("rotation_deadband", 0.05)),
        command_frame=str(tel_raw.get("command_frame", "tcp_relative")),
        hold_to_close=bool(tel_raw.get("hold_to_close", False)),
        release_pause_s=float(tel_raw.get("release_pause_s", 0.5)),
    )

    handeye_raw = raw.get("handeye_dir")
    if handeye_raw:
        he_path = Path(str(handeye_raw))
        if not he_path.is_absolute() and base_dir is not None:
            cand = (base_dir / he_path).resolve()
            he_path = cand if cand.exists() else (ASSETS_DIR.parent / he_path).resolve()
    else:
        he_path = ASSETS_DIR / "franka_fr3" / "handeye"

    img_wh = tuple(int(x) for x in raw.get("image_size_wh", (160, 120)))
    tac_wh = tuple(int(x) for x in raw.get("tactile_size_wh", (160, 120)))
    return RealHardwareConfig(
        embodiment=str(raw.get("embodiment", "franka")),
        hz=hz,
        handeye_dir=he_path,
        image_size_wh=(img_wh[0], img_wh[1]),
        tactile_size_wh=(tac_wh[0], tac_wh[1]),
        fps_points=int(raw.get("fps_points", 1024)),
        franka=franka,
        cameras=cameras,
        tactile_pads=tactile_pads,
        teleop=teleop,
    )


def _parse_cameras(entries: Any) -> tuple[RealSenseViewConfig, ...]:
    if isinstance(entries, dict):
        common_w = int(entries.get("width", 640))
        common_h = int(entries.get("height", 480))
        common_fps = int(entries.get("fps", 30))
        items = [
            {"name": k, "width": common_w, "height": common_h, "fps": common_fps, **v}
            for k, v in entries.items()
            if isinstance(v, dict)
        ]
    else:
        items = list(entries)
    out: list[RealSenseViewConfig] = []
    for item in items:
        name = str(item["name"])
        default_frame = "flange" if "wrist" in name else "base"
        out.append(
            RealSenseViewConfig(
                name=name,
                serial=str(item.get("serial", "")),
                frame=str(item.get("frame", default_frame)),
                width=int(item.get("width", 640)),
                height=int(item.get("height", 480)),
                fps=int(item.get("fps", 30)),
                rotate_180=bool(item.get("rotate_180", False)),
                calibrated_in_rotated_frame=bool(item.get("calibrated_in_rotated_frame", True)),
                enable_depth=bool(item.get("enable_depth", True)),
            )
        )
    return tuple(out)


def _parse_tactile(entries: Any) -> tuple[OpticalTactileConfig, ...]:
    if isinstance(entries, dict):
        items = [{"name": k, **v} for k, v in entries.items() if isinstance(v, dict)]
    else:
        items = list(entries)
    out: list[OpticalTactileConfig] = []
    for item in items:
        crop = item.get("crop_xywh")
        crop_tuple = tuple(int(v) for v in crop) if crop is not None else None
        out.append(
            OpticalTactileConfig(
                name=str(item["name"]),
                backend=str(item.get("backend", "gelsight")),
                serial=str(item.get("serial", "")),
                device_path=item.get("device_path") or None,
                output_type=str(item.get("output_type", "Rectify")),
                width=int(item["width"]) if item.get("width") is not None else None,
                height=int(item["height"]) if item.get("height") is not None else None,
                fps=int(item["fps"]) if item.get("fps") is not None else 30,
                fourcc=str(item["fourcc"]) if item.get("fourcc") else None,
                crop_xywh=crop_tuple,  # type: ignore[arg-type]
                rotate_degrees=int(item.get("rotate_degrees", 0)),
                flip_horizontal=bool(item.get("flip_horizontal", False)),
                flip_vertical=bool(item.get("flip_vertical", False)),
            )
        )
    return tuple(out)


def _vec3(val: Any) -> tuple[float, float, float]:
    seq = tuple(float(x) for x in val)
    if len(seq) != 3:
        raise ValueError(f"Expected 3 floats, got {val!r}")
    return (seq[0], seq[1], seq[2])
