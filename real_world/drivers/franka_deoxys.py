"""Hardened Deoxys ZMQ Franka FR3 / Panda hardware driver (`RealCartesianArm`).

Incorporates all production safety fixes for the Fudan Franka FR3 station:
- Python 3.12+ `asyncore` compatibility shim for upstream `deoxys.utils.config_utils`
- Model-aware (`fr3` vs `panda`) single-step joint delta + limit envelope intersection
- Packet-deduplicated monotonic source-timestamp freshness gate (rejects frozen Desk FCI streams)
- Dedicated gripper ZMQ ownership (`has_gripper=False` on `FrankaInterface` so arm control/hold
  never emits upstream Deoxys's implicit 80 mm gripper-open command)
- Live flange pose extraction (`O_T_F = O_T_EE @ inv(F_T_EE)`) for flange-mounted wrist hand-eye
- Stateless live-pose-anchored Cartesian delta clamping (zero stick immediately yields zero motion)
- Fault-safe target-free termination when telemetry is stale or out-of-envelope
"""
from __future__ import annotations

from collections import deque
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
from typing import Any
import numpy as np

from real_world.config import FrankaArmConfig
from real_world.drivers.robotiq_modbus import RobotiqModbusGripper
from real_world.safety import (
    SafetyStopError,
    SourceFreshnessTracker,
    check_tracking_error,
    clamp_cartesian_delta,
    limit_joint_delta,
)


def ensure_deoxys_python312_compat() -> None:
    """Provide a minimal `asyncore` stub on Python 3.12+ so upstream `deoxys.utils.config_utils` imports."""
    if "asyncore" not in sys.modules and importlib.util.find_spec("asyncore") is None:
        stub = types.ModuleType("asyncore")
        stub.dispatcher = object  # type: ignore[attr-defined]
        stub.loop = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        sys.modules["asyncore"] = stub


def inject_deoxys_path(deoxys_root: str | Path | None = None) -> Path | None:
    """Optionally prepend a user-configured `deoxys_root` (or `SENSETWIN_DEOXYS_ROOT`) to `sys.path`."""
    ensure_deoxys_python312_compat()
    raw = deoxys_root or os.environ.get("SENSETWIN_DEOXYS_ROOT")
    if not raw:
        return None
    root = Path(raw).expanduser().resolve()
    candidates = [root, root / "deoxys_control" / "deoxys", root / "deoxys"]
    for cand in candidates:
        if (cand / "deoxys").is_dir():
            text = str(cand)
            if text not in sys.path:
                sys.path.insert(0, text)
            return cand
    text = str(root)
    if text not in sys.path:
        sys.path.insert(0, text)
    return root


class DeoxysFrankaArm:
    """Production Franka FR3 / Panda controller over Deoxys ZMQ + Robotiq / Franka Hand."""

    def __init__(
        self,
        config: FrankaArmConfig | None = None,
        *,
        interface: Any = None,
        robotiq: RobotiqModbusGripper | None = None,
    ) -> None:
        self.config = config or FrankaArmConfig()
        self._interface = interface
        self._robotiq = robotiq
        self._osc_cfg: Any = None
        self._joint_cfg: Any = None
        self._joint_controller_type = self.config.joint_controller
        self._temp_cfg_path: Path | None = None
        self._lock = threading.RLock()
        self._freshness = SourceFreshnessTracker(
            stale_after_s=self.config.safety.state_stale_after_s,
            require_source_clock=True,
        )
        self._last_joint_target: np.ndarray | None = None
        self._measured_gripper_width_m: float = 0.5 * float(self.config.gripper_max_width_m)
        self._last_commanded_gripper_width_m: float | None = None
        self._last_gripper_poll_t: float = 0.0
        self._zmq_ctx: Any = None
        self._gripper_pub: Any = None
        self._gripper_sub: Any = None
        self._gripper_sub_stop = threading.Event()
        self._gripper_sub_thread: threading.Thread | None = None
        self._gripper_state_buf: deque[Any] = deque(maxlen=16)
        self._connected = interface is not None
        self.clamped_steps: int = 0

    @property
    def gripper_max_width_m(self) -> float:
        return float(self.config.gripper_max_width_m)

    @property
    def last_commanded_gripper_width_m(self) -> float | None:
        return self._last_commanded_gripper_width_m

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, *, wait_timeout_s: float = 8.0) -> None:
        """Open Deoxys ZMQ interface and configured gripper backend, then verify advancing FCI telemetry."""
        with self._lock:
            if self._interface is None:
                inject_deoxys_path(self.config.deoxys_root)
                try:
                    from deoxys import config_root
                    from deoxys.franka_interface import FrankaInterface
                    from deoxys.utils.config_utils import get_default_controller_config
                except ImportError as exc:
                    raise RuntimeError(
                        "deoxys is required for live DeoxysFrankaArm control "
                        "(set SENSETWIN_DEOXYS_ROOT or franka.deoxys_root in hardware YAML)"
                    ) from exc

                cfg_path = self._write_interface_yaml(Path(config_root))
                # CRITICAL: Always pass has_gripper=False so FrankaInterface.control() never sends
                # an implicit 80 mm full-open command on every arm step or during stop_motion(hold=True).
                self._interface = FrankaInterface(
                    str(cfg_path),
                    use_visualizer=False,
                    control_freq=max(1, int(round(self.config.control_hz))),
                    has_gripper=False,
                    automatic_gripper_reset=False,
                )
                self._joint_cfg = get_default_controller_config(self.config.joint_controller)
                self._joint_controller_type = self.config.joint_controller
                self._osc_cfg = get_default_controller_config("OSC_POSE")
                self._apply_osc_overrides()

            if self.config.gripper_backend == "deoxys_zmq":
                self._open_zmq_gripper_if_needed()
            elif self.config.gripper_backend == "robotiq_usb" and self._robotiq is None:
                rob_cfg = self.config.robotiq
                self._robotiq = RobotiqModbusGripper(
                    port=rob_cfg.port,
                    baudrate=rob_cfg.baudrate,
                    slave_id=rob_cfg.slave_id,
                    timeout_s=rob_cfg.timeout_s,
                    max_width_m=rob_cfg.max_width_m,
                )
                self._robotiq.connect(activate=rob_cfg.activate_on_connect)

            self._wait_for_fresh_state(timeout_s=wait_timeout_s)
            self._connected = True

    def close(self) -> None:
        """Cleanly release gripper serial/ZMQ handles, Deoxys ZMQ sockets, and temp YAML."""
        with self._lock:
            self._close_zmq_gripper()
            if self._robotiq is not None:
                try:
                    self._robotiq.close()
                except Exception:
                    pass
                finally:
                    self._robotiq = None
            interface = self._interface
            self._interface = None
            if interface is not None:
                close_fn = getattr(interface, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                for pub_attr in ("_publisher", "_gripper_publisher"):
                    sock = getattr(interface, pub_attr, None)
                    if sock is not None:
                        try:
                            sock.close(linger=100)
                        except Exception:
                            pass
                for sub_attr in ("_subscriber", "_gripper_subscriber"):
                    sock = getattr(interface, sub_attr, None)
                    if sock is not None:
                        try:
                            sock.close(linger=0)
                        except Exception:
                            pass
                ctx = getattr(interface, "_context", None)
                if ctx is not None:
                    try:
                        ctx.term()
                    except Exception:
                        pass
            if self._temp_cfg_path is not None:
                self._temp_cfg_path.unlink(missing_ok=True)
                self._temp_cfg_path = None
            self._last_joint_target = None
            self._connected = False

    def read_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        """Return `(joint_pos_7d_rad, gripper_width_m, ee_to_base_4x4_m)` after freshness check."""
        with self._lock:
            msg = self._latest_state_msg()
            q = np.asarray(msg.q, dtype=np.float32).reshape(7)
            # C++ Eigen / libfranka stores O_T_EE column-major (16 doubles) -> transpose!
            o_t_ee = np.asarray(msg.O_T_EE, dtype=np.float32).reshape(4, 4).T.copy()
            grip_m = self._read_gripper_width_m()
            return q, float(grip_m), o_t_ee

    def read_flange_pose(self) -> np.ndarray:
        """Return `(4, 4)` `flange_to_base` (`O_T_F = O_T_EE @ inv(F_T_EE)`) for flange-mounted hand-eye."""
        with self._lock:
            msg = self._latest_state_msg()
            o_t_ee = np.asarray(msg.O_T_EE, dtype=np.float64).reshape(4, 4).T
            f_t_ee = _extract_f_t_ee(msg)
            flange_to_base = o_t_ee @ np.linalg.inv(f_t_ee)
            return flange_to_base.astype(np.float32)

    def read_external_wrench(self) -> np.ndarray | None:
        """Return base-frame 6D external wrench `O_F_ext_hat_K` `[Fx, Fy, Fz, Tx, Ty, Tz]` if fresh."""
        with self._lock:
            if self._interface is None:
                return None
            msg = self._latest_state_msg()
            raw_wrench = getattr(msg, "O_F_ext_hat_K", None)
            if raw_wrench is None or len(raw_wrench) != 6:
                return None
            return np.asarray(raw_wrench, dtype=np.float32).reshape(6)

    def send_action(self, target_positions: np.ndarray) -> np.ndarray:
        """Execute one bounded 8D joint + gripper action `[q0..q6, gripper_cmd]` and return bounded target."""
        cmd = np.asarray(target_positions, dtype=np.float64).ravel()
        expected_sizes = (7, 8) if self.config.gripper_backend == "none" else (8,)
        if cmd.size not in expected_sizes or not np.all(np.isfinite(cmd)):
            raise SafetyStopError(
                f"Expected finite {expected_sizes}D Franka joint command; got shape {cmd.shape}"
            )
        with self._lock:
            self._require_interface()
            measured_q, _, _ = self.read_state()
            saf = self.config.safety
            check_tracking_error(
                measured_q,
                self._last_joint_target,
                max_tracking_error_rad=saf.max_tracking_error_rad,
            )
            bounded_q, clamped = limit_joint_delta(
                measured_q,
                cmd[:7],
                max_delta_rad=saf.max_joint_delta_rad,
                robot_model=self.config.robot_model,
                margin_rad=saf.joint_limit_margin_rad,
            )
            if clamped:
                self.clamped_steps += 1
            arm_action = bounded_q.astype(np.float64).tolist() + [-1.0]
            self._interface.control(
                controller_type=self._joint_controller_type,
                action=arm_action,
                controller_cfg=self._joint_cfg,
            )
            self._last_joint_target = bounded_q.copy()
            grip_sym = float(np.clip(cmd[7], -1.0, 1.0)) if cmd.size == 8 else -1.0
            if cmd.size == 8:
                self._command_gripper(grip_sym)
            return np.concatenate([bounded_q, np.array([grip_sym], dtype=np.float32)]).astype(np.float32)

    def send_cartesian_delta(self, delta_action: np.ndarray) -> np.ndarray:
        """Execute one workspace-bounded 7D base-frame Cartesian delta `[dx, dy, dz, drx, dry, drz, grip]`."""
        cmd = np.asarray(delta_action, dtype=np.float64).ravel()
        if cmd.size != 7 or not np.all(np.isfinite(cmd)):
            raise SafetyStopError(f"Expected finite 7D Cartesian delta; got shape {cmd.shape}")
        with self._lock:
            self._require_interface()
            _, _, ee_to_base = self.read_state()
            saf = self.config.safety
            current_pos = ee_to_base[:3, 3]
            _, eff_dpos, eff_drot = clamp_cartesian_delta(
                current_pos,
                cmd[:3],
                cmd[3:6],
                workspace_low_m=saf.workspace_low_m,
                workspace_high_m=saf.workspace_high_m,
                max_step_pos_m=saf.max_step_pos_m,
                max_step_rot_rad=saf.max_step_rot_rad,
            )
            self._last_joint_target = None

            t_scale = max(
                1e-6,
                float(self.config.osc_action_scale_translation)
                * float(self.config.osc_translation_scale_multiplier),
            )
            r_scale = max(1e-6, float(self.config.osc_action_scale_rotation))
            scaled_pos = (eff_dpos.astype(np.float64) / t_scale).tolist()
            scaled_rot = (eff_drot.astype(np.float64) / r_scale).tolist()
            osc_action = scaled_pos + scaled_rot + [-1.0]
            self._interface.control(
                controller_type="OSC_POSE",
                action=osc_action,
                controller_cfg=self._osc_cfg,
            )
            grip_sym = float(np.clip(cmd[6], -1.0, 1.0))
            self._command_gripper(grip_sym)
            return np.array(
                [
                    eff_dpos[0],
                    eff_dpos[1],
                    eff_dpos[2],
                    eff_drot[0],
                    eff_drot[1],
                    eff_drot[2],
                    grip_sym,
                ],
                dtype=np.float32,
            )

    def stop_motion(self, *, hold: bool = True) -> None:
        """Safely stop motion at normal rollout end without moving fingers or commanding stale targets.

        When `hold=True`, verifies that telemetry is currently fresh and within the configured
        `robot_model` (`fr3`/`panda`) envelope before holding current joint angles. If telemetry is
        stale or out-of-envelope, falls back immediately to target-free `terminate_motion()`.
        """
        with self._lock:
            if self._interface is None:
                return
            if hold:
                try:
                    msg = self._latest_state_msg()
                    measured_q = np.asarray(msg.q, dtype=np.float64).reshape(7)
                    hold_q, _ = limit_joint_delta(
                        measured_q,
                        measured_q,
                        max_delta_rad=self.config.safety.max_joint_delta_rad,
                        robot_model=self.config.robot_model,
                        margin_rad=self.config.safety.joint_limit_margin_rad,
                    )
                except SafetyStopError:
                    self.terminate_motion()
                    return
                self._interface.control(
                    controller_type=self._joint_controller_type,
                    action=hold_q.astype(np.float64).tolist() + [-1.0],
                    controller_cfg=self._joint_cfg,
                )
                self._last_joint_target = hold_q.copy()
                return
            self.terminate_motion()

    def terminate_motion(self) -> None:
        """Send target-free `termination=True` to halt the Deoxys control callback immediately."""
        with self._lock:
            if self._interface is None:
                return
            self._last_joint_target = None
            req_stop = getattr(self._interface, "request_stop", None)
            if callable(req_stop):
                req_stop()
                return
            pub = getattr(self._interface, "_publisher", None)
            if pub is not None:
                from deoxys.proto.franka_interface import franka_controller_pb2

                message = franka_controller_pb2.FrankaControlMessage()
                message.termination = True
                pub.send(message.SerializeToString())

    def _command_gripper(self, symmetric_cmd: float) -> None:
        """Command normalized symmetric opening `[-1.0 (closed), +1.0 (full open)]`."""
        open_fraction = float(np.clip(0.5 * (float(symmetric_cmd) + 1.0), 0.0, 1.0))
        width_m = open_fraction * float(self.config.gripper_max_width_m)
        self._last_commanded_gripper_width_m = width_m
        backend = self.config.gripper_backend
        if backend == "none":
            return
        if backend == "robotiq_usb":
            if self._robotiq is None:
                return
            rob = self.config.robotiq
            speed = rob.open_speed if open_fraction >= 0.5 else rob.close_speed
            force = rob.open_force if open_fraction >= 0.5 else rob.close_force
            self._robotiq.move_open_fraction(open_fraction, speed=speed, force=force)
            return
        if backend == "deoxys_zmq":
            self._send_deoxys_gripper_move(width_m)

    def _send_deoxys_gripper_move(self, width_m: float) -> None:
        pub = self._gripper_pub
        if pub is None and self._interface is not None:
            pub = getattr(self._interface, "_gripper_publisher", None)
        if pub is None:
            return
        send_move = getattr(pub, "send_move", None)
        clamped_w = float(np.clip(width_m, 0.0, self.config.gripper_max_width_m))
        if callable(send_move):
            send_move(clamped_w)
            return
        inject_deoxys_path(self.config.deoxys_root)
        from deoxys.proto.franka_interface import franka_controller_pb2 as pb

        mv = pb.FrankaGripperMoveMessage()
        mv.width = clamped_w
        mv.speed = 0.1
        ctrl = pb.FrankaGripperControlMessage()
        ctrl.control_msg.Pack(mv)
        pub.send(ctrl.SerializeToString())

    def _read_gripper_width_m(self) -> float:
        backend = self.config.gripper_backend
        now = time.monotonic()
        if backend == "robotiq_usb" and self._robotiq is not None:
            if now - self._last_gripper_poll_t >= 0.03:
                try:
                    st = self._robotiq.read_state()
                    self._measured_gripper_width_m = st.width_m(self.config.gripper_max_width_m)
                    self._last_gripper_poll_t = now
                except Exception:
                    pass
            return self._measured_gripper_width_m
        if backend == "deoxys_zmq":
            if self._gripper_state_buf:
                self._measured_gripper_width_m = float(
                    getattr(self._gripper_state_buf[-1], "width", self._measured_gripper_width_m)
                )
            elif self._interface is not None:
                gbuf = getattr(self._interface, "_gripper_state_buffer", None)
                if gbuf:
                    self._measured_gripper_width_m = float(
                        getattr(gbuf[-1], "width", self._measured_gripper_width_m)
                    )
        return self._measured_gripper_width_m

    def _open_zmq_gripper_if_needed(self) -> None:
        if self._gripper_pub is not None:
            return
        if self._interface is not None and getattr(self._interface, "_gripper_publisher", None) is not None:
            return
        try:
            import zmq
        except ImportError as exc:
            raise RuntimeError("pyzmq is required for gripper_backend='deoxys_zmq'") from exc
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        pub.setsockopt(zmq.LINGER, 100)
        pub.connect(f"tcp://{self.config.nuc_ip}:{self.config.gripper_pub_port}")

        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.CONFLATE, 1)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        sub.connect(f"tcp://{self.config.nuc_ip}:{self.config.gripper_sub_port}")

        self._zmq_ctx = ctx
        self._gripper_pub = pub
        self._gripper_sub = sub
        self._gripper_sub_stop.clear()
        self._gripper_sub_thread = threading.Thread(
            target=self._gripper_sub_loop,
            name="sensetwin-deoxys-gripper-sub",
            daemon=True,
        )
        self._gripper_sub_thread.start()

    def _gripper_sub_loop(self) -> None:
        import zmq

        inject_deoxys_path(self.config.deoxys_root)
        try:
            from deoxys.proto.franka_interface import franka_robot_state_pb2 as state_pb
        except Exception:
            state_pb = None
        while not self._gripper_sub_stop.is_set() and self._gripper_sub is not None:
            try:
                if self._gripper_sub.poll(timeout=100):
                    raw = self._gripper_sub.recv(flags=zmq.NOBLOCK)
                    if state_pb is not None:
                        gmsg = state_pb.FrankaGripperStateMessage()
                        gmsg.ParseFromString(raw)
                        self._gripper_state_buf.append(gmsg)
            except Exception:
                time.sleep(0.02)

    def _close_zmq_gripper(self) -> None:
        self._gripper_sub_stop.set()
        if self._gripper_sub_thread is not None:
            self._gripper_sub_thread.join(timeout=1.0)
            self._gripper_sub_thread = None
        if self._gripper_pub is not None:
            try:
                self._gripper_pub.close(linger=100)
            except Exception:
                pass
            self._gripper_pub = None
        if self._gripper_sub is not None:
            try:
                self._gripper_sub.close(linger=0)
            except Exception:
                pass
            self._gripper_sub = None
        if self._zmq_ctx is not None:
            try:
                self._zmq_ctx.term()
            except Exception:
                pass
            self._zmq_ctx = None

    def _latest_state_msg(self) -> Any:
        self._require_interface()
        buf = getattr(self._interface, "_state_buffer", None)
        if not buf:
            raise SafetyStopError("No Franka state packets received from Deoxys")
        msg = buf[-1]
        now = time.monotonic()
        src_time = _extract_source_timestamp_s(msg)
        self._freshness.observe(src_time, now, packet_token=(id(msg), src_time))
        self._freshness.require_fresh(now)
        return msg

    def _wait_for_fresh_state(self, *, timeout_s: float) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            buf = getattr(self._interface, "_state_buffer", None)
            if buf:
                msg = buf[-1]
                now = time.monotonic()
                src = _extract_source_timestamp_s(msg)
                self._freshness.observe(src, now, packet_token=(id(msg), src))
                ok, _ = self._freshness.is_fresh(now)
                if ok and self._freshness.advances_seen >= 1:
                    return
            time.sleep(0.02)
        raise SafetyStopError(
            f"Timed out waiting for advancing Franka FCI telemetry on "
            f"{self.config.nuc_ip}:{self.config.arm_sub_port} (verify franka-interface & Desk FCI ON)"
        )

    def _apply_osc_overrides(self) -> None:
        if self._osc_cfg is None:
            return
        try:
            self._osc_cfg.Kp.translation = [float(self.config.osc_kp_translation)] * 3
            self._osc_cfg.Kp.rotation = [float(self.config.osc_kp_rotation)] * 3
            self._osc_cfg.action_scale.translation = float(self.config.osc_action_scale_translation)
            self._osc_cfg.action_scale.rotation = float(self.config.osc_action_scale_rotation)
        except AttributeError:
            pass

    def _write_interface_yaml(self, config_root: Path) -> Path:
        import yaml

        candidate = Path(self.config.deoxys_config)
        if not candidate.is_file():
            candidate = config_root / self.config.deoxys_config
        base_doc: dict[str, Any] = {}
        if candidate.is_file():
            base_doc = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
        if self.config.robot_ip:
            base_doc.setdefault("ROBOT", {})["IP"] = self.config.robot_ip
        nuc = base_doc.setdefault("NUC", {})
        nuc["IP"] = self.config.nuc_ip
        nuc["SUB_PORT"] = self.config.arm_pub_port
        nuc["PUB_PORT"] = self.config.arm_sub_port
        nuc["GRIPPER_SUB_PORT"] = self.config.gripper_pub_port
        nuc["GRIPPER_PUB_PORT"] = self.config.gripper_sub_port
        pc = base_doc.setdefault("PC", {})
        pc.setdefault("IP", "127.0.0.1")

        fd, tmp_name = tempfile.mkstemp(prefix="sensetwin_deoxys_", suffix=".yml")
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_text(yaml.safe_dump(base_doc), encoding="utf-8")
        self._temp_cfg_path = tmp_path
        return tmp_path

    def _require_interface(self) -> None:
        if self._interface is None:
            raise SafetyStopError("DeoxysFrankaArm is not connected")


def _extract_f_t_ee(msg: Any) -> np.ndarray:
    """Extract `(4, 4)` flange-to-EE transform `F_T_EE` (column-major in `libfranka`), defaulting to `I`."""
    raw = getattr(msg, "F_T_EE", None)
    if raw is None or len(raw) != 16:
        return np.eye(4, dtype=np.float64)
    mat = np.asarray(raw, dtype=np.float64).reshape(4, 4).T.copy()
    det = float(np.linalg.det(mat[:3, :3]))
    if not np.all(np.isfinite(mat)) or abs(det - 1.0) > 0.05:
        return np.eye(4, dtype=np.float64)
    mat[3, :] = [0.0, 0.0, 0.0, 1.0]
    return mat


def _extract_source_timestamp_s(msg: Any) -> float | None:
    t_field = getattr(msg, "time", None)
    if t_field is not None:
        nsec = getattr(t_field, "toNSec", 0)
        if isinstance(nsec, (int, float)) and nsec > 0:
            return float(nsec) * 1e-9
        msec = getattr(t_field, "toMSec", 0)
        if isinstance(msec, (int, float)) and msec > 0:
            return float(msec) * 1e-3
        sec = getattr(t_field, "toSec", None)
        if isinstance(sec, (int, float)) and sec > 0:
            return float(sec)
    ts = getattr(msg, "timestamp", None)
    if isinstance(ts, (int, float)) and float(ts) > 0.0:
        return float(ts)
    return None
