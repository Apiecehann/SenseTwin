"""Zero-motion, non-destructive read-only hardware preflight (`--doctor`) for physical robot stations.

Guarantees:
- Never opens ZMQ command PUB sockets (`5555` / `5557`) and never sends arm or gripper commands
- Never opens `/dev/ttyUSB*` serial ports or steals cameras from active processes
- In live mode (`offline=False`, default): enforces advancing decoded FCI telemetry, free direct-USB
  serial port when `gripper_backend == 'robotiq_usb'`, calibrated depth extrinsics, and exact serial
  presence for every configured RealSense / tactile sensor (returning `FAIL` if unusable).
- In offline inventory mode (`offline=True`, `--doctor --offline`): checks static workstation
  calibration & USB/socket inventory without failing when `franka-interface` is intentionally stopped
  or devices are held by another session.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import socket
import time
from typing import Any
import numpy as np

from real_world.aligner import SenseTwinObservationAligner
from real_world.config import RealHardwareConfig
from real_world.drivers.franka_deoxys import _extract_source_timestamp_s, inject_deoxys_path
from real_world.drivers.robotiq_modbus import resolve_robotiq_port, serial_port_owners
from real_world.drivers.tactile_optical import resolve_v4l_device


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    """Single read-only preflight check result."""

    name: str
    status: str  # "OK" | "WARN" | "FAIL"
    detail: str


def run_hardware_doctor(
    config: RealHardwareConfig,
    *,
    offline: bool = False,
    probe_zmq_state: bool = True,
    zmq_timeout_s: float = 0.6,
) -> tuple[bool, list[DoctorCheck]]:
    """Run all passive, zero-motion hardware diagnostics and return `(all_passed, checks)`."""
    checks: list[DoctorCheck] = []
    checks.append(_check_handeye_files(config, offline=offline))
    checks.extend(
        _check_franka_ports_and_telemetry(
            config,
            offline=offline,
            probe_zmq=probe_zmq_state,
            timeout_s=zmq_timeout_s,
        )
    )
    checks.append(_check_robotiq_serial_passive(config, offline=offline))
    checks.extend(_check_realsense_passive(config, offline=offline))
    checks.extend(_check_tactile_passive(config, offline=offline))
    checks.append(_check_spacemouse_passive())
    passed = not any(c.status == "FAIL" for c in checks)
    return passed, checks


def format_doctor_report(checks: list[DoctorCheck], *, offline: bool = False) -> str:
    mode_tag = "OFFLINE INVENTORY" if offline else "LIVE PREFLIGHT"
    lines = [f"[SenseTwin Real-World Doctor | ZERO-MOTION READ-ONLY | {mode_tag}]"]
    for item in checks:
        lines.append(f"  [{item.status:4s}] {item.name}: {item.detail}")
    return "\n".join(lines)


def _tcp_port_open(host: str, port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _check_handeye_files(config: RealHardwareConfig, *, offline: bool) -> DoctorCheck:
    handeye_dir = config.handeye_dir
    loaded = SenseTwinObservationAligner.load_franka_handeye_defaults(handeye_dir)
    matrices = {k: v for k, v in loaded.items() if isinstance(v, np.ndarray) and v.shape == (4, 4)}

    required_keys: set[str] = set()
    for cam in config.cameras:
        if cam.enable_depth:
            required_keys.add("wrist_T_flange" if cam.frame in ("flange", "ee") else "scene_T_base")

    missing_req = sorted(k for k in required_keys if k not in matrices)
    if not matrices:
        status = "FAIL" if (required_keys and not offline) else "WARN"
        return DoctorCheck(
            "handeye_extrinsics",
            status,
            f"no hand_eye_*.npy or report JSON found under {handeye_dir}"
            + (f" (required: {missing_req})" if missing_req else ""),
        )
    if missing_req and not offline:
        return DoctorCheck(
            "handeye_extrinsics",
            "FAIL",
            f"missing required depth calibration(s) {missing_req} under {handeye_dir}",
        )

    summaries: list[str] = []
    for key in sorted(k for k in matrices if k != "wrist_T_ee"):
        mat = matrices[key]
        rot = mat[:3, :3].astype(np.float64)
        ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3)))
        det = float(np.linalg.det(rot))
        t_norm = float(np.linalg.norm(mat[:3, 3]))
        if ortho_err > 1e-2 or abs(det - 1.0) > 1e-2 or not (0.005 <= t_norm <= 3.0):
            return DoctorCheck(
                "handeye_extrinsics",
                "FAIL",
                f"{key} invalid after metric normalization (det={det:.4f}, ortho_err={ortho_err:.4e}, |t|={t_norm:.3f}m)",
            )
        frame_note = loaded.get("wrist_frame", "flange") if "wrist" in key else loaded.get("scene_frame", "base")
        summaries.append(f"{key}({frame_note})=|t|={t_norm:.3f}m")
    return DoctorCheck("handeye_extrinsics", "OK", ", ".join(summaries))


def _check_franka_ports_and_telemetry(
    config: RealHardwareConfig,
    *,
    offline: bool,
    probe_zmq: bool,
    timeout_s: float,
) -> list[DoctorCheck]:
    arm = config.franka
    out: list[DoctorCheck] = []
    arm_sub_up = _tcp_port_open(arm.nuc_ip, arm.arm_sub_port)
    grip_sub_up = _tcp_port_open(arm.nuc_ip, arm.gripper_sub_port)
    need_grip_zmq = arm.gripper_backend == "deoxys_zmq"

    if not arm_sub_up or (need_grip_zmq and not grip_sub_up):
        port_status = "WARN" if offline else "FAIL"
    else:
        port_status = "OK"

    out.append(
        DoctorCheck(
            "deoxys_zmq_ports",
            port_status,
            f"arm_state({arm.nuc_ip}:{arm.arm_sub_port})={'LISTENING' if arm_sub_up else 'DOWN'}, "
            f"gripper_state({arm.nuc_ip}:{arm.gripper_sub_port})={'LISTENING' if grip_sub_up else 'DOWN'} "
            f"(gripper_backend={arm.gripper_backend!r})",
        )
    )
    if not probe_zmq:
        return out
    if arm_sub_up:
        out.append(
            _probe_zmq_sub_readonly(
                arm.nuc_ip,
                arm.arm_sub_port,
                arm.deoxys_root,
                "arm",
                timeout_s,
                required=not offline,
            )
        )
    if grip_sub_up:
        out.append(
            _probe_zmq_sub_readonly(
                arm.nuc_ip,
                arm.gripper_sub_port,
                arm.deoxys_root,
                "gripper",
                timeout_s,
                required=(need_grip_zmq and not offline),
            )
        )
    return out


def _probe_zmq_sub_readonly(
    host: str,
    port: int,
    deoxys_root: str | None,
    kind: str,
    timeout_s: float,
    *,
    required: bool,
) -> DoctorCheck:
    """Subscribe passively to a ZMQ PUB stream (`5556` or `5558`) without ever opening command ports."""
    bad_status = "FAIL" if required else "WARN"
    try:
        import zmq
    except ImportError:
        return DoctorCheck(f"zmq_{kind}_telemetry", bad_status, "pyzmq not installed; cannot verify live stream")

    inject_deoxys_path(deoxys_root)
    pb_mod: Any = None
    try:
        from deoxys.proto.franka_interface import franka_robot_state_pb2 as pb_mod
    except ImportError:
        pb_mod = None

    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.RCVTIMEO, max(100, int(timeout_s * 500)))
    sock.connect(f"tcp://{host}:{port}")
    payloads: list[bytes] = []
    deadline = time.monotonic() + float(timeout_s)
    try:
        while time.monotonic() < deadline and len(payloads) < 3:
            try:
                payloads.append(sock.recv())
            except Exception:
                break
    finally:
        sock.close(linger=0)
        ctx.term()

    if not payloads:
        return DoctorCheck(
            f"zmq_{kind}_telemetry",
            bad_status,
            f"port {host}:{port} open but 0 packets received within {timeout_s:.2f}s",
        )
    if pb_mod is None:
        return DoctorCheck(
            f"zmq_{kind}_telemetry",
            bad_status,
            f"received {len(payloads)} raw packets ({len(payloads[-1])} bytes), "
            "but deoxys protobuf decoder is not in PYTHONPATH (set SENSETWIN_DEOXYS_ROOT)",
        )

    timestamps: list[float] = []
    detail = ""
    try:
        for raw in payloads:
            if kind == "arm":
                msg = pb_mod.FrankaRobotStateMessage()
                msg.ParseFromString(raw)
                if len(msg.q) != 7:
                    return DoctorCheck(
                        f"zmq_{kind}_telemetry",
                        bad_status,
                        f"decoded packet has {len(msg.q)} joints (expected 7)",
                    )
                ts = _extract_source_timestamp_s(msg)
                if ts is not None:
                    timestamps.append(ts)
                q = np.round(np.asarray(msg.q, dtype=np.float64), 3).tolist()
                detail = f"q_rad={q}"
            else:
                msg = pb_mod.FrankaGripperStateMessage()
                msg.ParseFromString(raw)
                ts = _extract_source_timestamp_s(msg)
                if ts is not None:
                    timestamps.append(ts)
                detail = f"width_m={float(msg.width):.4f}/{float(msg.max_width):.4f}"
    except Exception as exc:
        return DoctorCheck(f"zmq_{kind}_telemetry", bad_status, f"protobuf decode failed: {exc}")

    if kind == "arm":
        if len(timestamps) < 2:
            return DoctorCheck(
                f"zmq_{kind}_telemetry",
                bad_status,
                f"need >=2 timestamped packets to verify advancing FCI clock (got {len(timestamps)}); {detail}",
            )
        if timestamps[-1] <= timestamps[0] + 1e-9:
            return DoctorCheck(
                f"zmq_{kind}_telemetry",
                bad_status,
                f"packets arriving but source timestamp frozen ({timestamps[0]:.3f}s) — check Desk FCI mode! {detail}",
            )
    elif len(timestamps) >= 2 and timestamps[-1] <= timestamps[0] + 1e-9:
        return DoctorCheck(
            f"zmq_{kind}_telemetry",
            bad_status,
            f"gripper source timestamp frozen ({timestamps[0]:.3f}s); {detail}",
        )

    return DoctorCheck(
        f"zmq_{kind}_telemetry",
        "OK",
        f"{len(payloads)} fresh decoded packets; {detail}",
    )


def _check_robotiq_serial_passive(config: RealHardwareConfig, *, offline: bool) -> DoctorCheck:
    backend = config.franka.gripper_backend
    port = resolve_robotiq_port(config.franka.robotiq.port)
    exists = Path(port).exists()
    need_direct_usb = (backend == "robotiq_usb") and (not offline)
    if not exists:
        return DoctorCheck(
            "robotiq_serial",
            "FAIL" if need_direct_usb else "WARN",
            f"{port} not present on this host (gripper_backend={backend!r})",
        )
    owners = serial_port_owners(port)
    if owners:
        return DoctorCheck(
            "robotiq_serial",
            "FAIL" if need_direct_usb else "OK",
            f"{port} is currently held by {owners} "
            + (
                "(blocks direct gripper_backend='robotiq_usb'; switch to 'deoxys_zmq' or stop owner)"
                if need_direct_usb
                else "(not touched; compatible with gripper_backend='deoxys_zmq' or offline audit)"
            ),
        )
    return DoctorCheck("robotiq_serial", "OK", f"{port} present and free (not opened in read-only mode)")


def _check_realsense_passive(config: RealHardwareConfig, *, offline: bool) -> list[DoctorCheck]:
    if not config.cameras:
        return [DoctorCheck("realsense_cameras", "OK", "no cameras configured")]
    enumerated: dict[str, str] = {}
    rs_note = ""
    try:
        import pyrealsense2 as rs

        for dev in rs.context().query_devices():
            try:
                sn = dev.get_info(rs.camera_info.serial_number)
                name = dev.get_info(rs.camera_info.name)
                enumerated[str(sn)] = str(name)
            except Exception:
                continue
    except ImportError:
        rs_note = "pyrealsense2 not installed"
    except Exception as exc:
        rs_note = f"query_devices note: {exc}"

    by_id_dir = Path("/dev/v4l/by-id")
    v4l_entries = [p.name for p in sorted(by_id_dir.glob("*RealSense*index0"))] if by_id_dir.is_dir() else []

    out: list[DoctorCheck] = []
    bad_status = "WARN" if offline else "FAIL"
    for cam in config.cameras:
        matching_v4l = [e for e in v4l_entries if (not cam.serial or cam.serial in e)]
        if cam.serial and cam.serial in enumerated:
            out.append(
                DoctorCheck(
                    f"camera:{cam.name}",
                    "OK",
                    f"serial={cam.serial} ({enumerated[cam.serial]}), frame={cam.frame}, rotate_180={cam.rotate_180}",
                )
            )
        elif matching_v4l:
            out.append(
                DoctorCheck(
                    f"camera:{cam.name}",
                    "WARN" if offline else ("OK" if not rs_note else "FAIL"),
                    f"serial={cam.serial!r} matched V4L2 node {matching_v4l}"
                    + (f" ({rs_note})" if rs_note else ""),
                )
            )
        else:
            out.append(
                DoctorCheck(
                    f"camera:{cam.name}",
                    bad_status,
                    f"requested serial={cam.serial!r} not found (enumerated={sorted(enumerated)}, v4l={v4l_entries})"
                    + (f" ({rs_note})" if rs_note else ""),
                )
            )
    return out


def _check_tactile_passive(config: RealHardwareConfig, *, offline: bool) -> list[DoctorCheck]:
    if not config.tactile_pads:
        return [DoctorCheck("tactile_pads", "OK", "no optical tactile pads configured")]
    out: list[DoctorCheck] = []
    bad_status = "WARN" if offline else "FAIL"
    for pad in config.tactile_pads:
        if pad.backend.lower() == "xense":
            try:
                import importlib.util

                has_sdk = importlib.util.find_spec("xensesdk") is not None
            except Exception:
                has_sdk = False
            out.append(
                DoctorCheck(
                    f"tactile:{pad.name}",
                    "OK" if has_sdk else bad_status,
                    f"backend=xense serial={pad.serial!r} xensesdk_installed={has_sdk}",
                )
            )
        else:
            dev = pad.device_path or resolve_v4l_device(pad.serial)
            out.append(
                DoctorCheck(
                    f"tactile:{pad.name}",
                    "OK" if dev else bad_status,
                    f"backend={pad.backend} serial={pad.serial!r} resolved_v4l={dev!r}",
                )
            )
    return out


def _check_spacemouse_passive() -> DoctorCheck:
    try:
        from real_world.drivers.spacemouse import find_spacemouse_hid

        vid, pid, name = find_spacemouse_hid()
        return DoctorCheck("spacemouse_hid", "OK", f"{name} ({vid:#06x}:{pid:#06x})")
    except Exception as exc:
        hidraws = sorted(str(p) for p in Path("/dev").glob("hidraw*")) if Path("/dev").is_dir() else []
        suffix = f"; /dev/hidraw*={len(hidraws)} nodes" if hidraws else ""
        return DoctorCheck("spacemouse_hid", "WARN", f"{exc}{suffix}")
