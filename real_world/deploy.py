"""30 Hz action-chunking real-world deployment loop for trained SenseTwin checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import time
import numpy as np
import torch

from real_world.aligner import SenseTwinObservationAligner
from real_world.interfaces import RealRGBDCamera, RealRobotArm, RealTactileSensor
from real_world.policy_inputs import prepare_policy_inputs
from real_world.robots import validate_policy_for_embodiment
from real_world.rotation import matrix_to_rotvec, quat_xyzw_to_matrix
from real_world.specs import CameraCalibration, RealObservationFrame
from sensetwin.learning.policies.checkpoint import (
    identity_of,
    load_checkpoint,
    load_policy_from_payload,
)
from sensetwin.learning.policies.chunk_execution import ActionPrefixExecutor
from sensetwin.learning.policies.interfaces import as_action_chunk
from sensetwin.sensors.tactile.tactile_frame import TactileFrame

__all__ = ["RealWorldPolicyRunner", "validate_policy_for_embodiment"]


class RealWorldPolicyRunner:
    """Executes a local checkpoint or remote policy on hardware at `hz`."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        arm: RealRobotArm,
        cameras: dict[str, RealRGBDCamera] | None = None,
        tactile_pads: dict[str, RealTactileSensor] | None = None,
        *,
        aligner: SenseTwinObservationAligner | None = None,
        hz: float = 30.0,
        device: str = "cpu",
        execute_steps: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        ckpt_path = Path(checkpoint_path)
        loaded_payload = load_checkpoint(ckpt_path) if payload is None else payload
        policy = load_policy_from_payload(loaded_payload, device=device)
        self._configure(
            loaded_payload,
            identity_of(loaded_payload),
            policy,
            arm,
            cameras,
            tactile_pads,
            aligner,
            hz,
            device,
            execute_steps,
        )

    @classmethod
    def from_policy(
        cls,
        policy: Any,
        arm: RealRobotArm,
        cameras: dict[str, RealRGBDCamera] | None = None,
        tactile_pads: dict[str, RealTactileSensor] | None = None,
        *,
        aligner: SenseTwinObservationAligner | None = None,
        hz: float = 30.0,
        device: str = "cpu",
        execute_steps: int | None = None,
    ) -> "RealWorldPolicyRunner":
        """Builds a runner around a policy that has no local checkpoint."""
        runner = cls.__new__(cls)
        runner._configure(
            {},
            None,
            policy,
            arm,
            cameras,
            tactile_pads,
            aligner,
            hz,
            device,
            execute_steps,
        )
        return runner

    def _configure(
        self,
        payload: dict[str, Any],
        identity: Any,
        policy: Any,
        arm: RealRobotArm,
        cameras: dict[str, RealRGBDCamera] | None,
        tactile_pads: dict[str, RealTactileSensor] | None,
        aligner: SenseTwinObservationAligner | None,
        hz: float,
        device: str,
        execute_steps: int | None,
    ) -> None:
        self.payload = payload
        self.identity = identity
        self.policy = policy
        _validate_runner_policy(policy, identity, arm)
        self.device = torch.device(device)
        self.arm = arm
        self.cameras = _default(cameras, {})
        self.tactile_pads = _default(tactile_pads, {})
        self.aligner = aligner if aligner is not None else SenseTwinObservationAligner.from_checkpoint_payload(payload)
        self.hz = float(hz)
        self.executor = ActionPrefixExecutor(
            execute_steps=execute_steps
        )
        self.plans = 0

    def capture_observation(
        self,
        *,
        jaw_wrench_6d: np.ndarray | None = None,
        audio_mel: np.ndarray | None = None,
    ) -> RealObservationFrame:
        q, grip, ee_to_base = self.arm.read_state()
        flange_to_base = None
        flange_reader = getattr(self.arm, "read_flange_pose", None)
        if callable(flange_reader):
            flange_to_base = flange_reader()
        ee_wrench = None
        wrench_reader = getattr(self.arm, "read_external_wrench", None)
        if callable(wrench_reader):
            ee_wrench = wrench_reader()
        max_grip_m = float(getattr(self.arm, "gripper_max_width_m", 0.085))
        rgb, depth = {}, {}
        for name, cam in self.cameras.items():
            c_rgb, c_dep = cam.read_rgbd()
            rgb[name] = c_rgb
            depth[name] = c_dep
        tactile = {
            name: TactileFrame(rgb=sensor.read_tactile_rgb())
            for name, sensor in self.tactile_pads.items()
        }
        ee_arr = None if ee_to_base is None else np.asarray(ee_to_base, dtype=np.float32)
        fl_arr = None if flange_to_base is None else np.asarray(flange_to_base, dtype=np.float32)
        return RealObservationFrame(
            timestamp_s=time.monotonic(),
            joint_pos=q,
            gripper_width=grip,
            rgb=rgb,
            depth_m=depth,
            tactile=tactile,
            jaw_wrench_6d=jaw_wrench_6d,
            audio_mel=audio_mel,
            ee_to_base=ee_arr,
            flange_to_base=fl_arr,
            ee_wrench_6d=ee_wrench,
            gripper_max_width_m=max_grip_m,
        )

    def build_policy_inputs(
        self, aligned: dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
        """Pack an aligned real-world frame into `(observation_dict, sensed_dict)` matching `policy.act(...)`."""
        return prepare_policy_inputs(
            aligned,
            self.policy,
            self.device,
        )

    def step_once(
        self,
        calibrations: dict[str, CameraCalibration] | None = None,
        *,
        audio_mel: np.ndarray | None = None,
    ) -> np.ndarray:
        """Capture one frame and command the first ``N`` steps of each chunk."""
        obs = self.capture_observation(audio_mel=audio_mel)
        aligned = self.aligner.align_frame(obs, calibrations=calibrations)
        stale = self.executor.stale_rows(1, self.device)
        if bool(stale.any()):
            obs_dict, sensed_dict = self.build_policy_inputs(aligned)
            answer = self.policy.act(obs_dict, sensed=sensed_dict)
            chunk = as_action_chunk(
                answer,
                num_envs=1,
                action_dim=int(self.policy.config.action_dim),
            ).to(device=self.device, dtype=torch.float32)
            self.executor.install(chunk, stale)
            self.plans += 1
        raw_action = self.executor.action(1)[0].detach().cpu().numpy()
        station_max_m = float(getattr(self.arm, "gripper_max_width_m", 0.085))
        action = _real_action(self.policy, raw_action, station_max_width_m=station_max_m)
        if _is_cartesian_policy(self.policy):
            delta_cmd = _to_cartesian_delta_command(self.policy, action, obs.ee_to_base)
            self.arm.send_cartesian_delta(delta_cmd)  # type: ignore[attr-defined]
            return delta_cmd
        self.arm.send_action(action)
        return action

    def close(self) -> None:
        """Closes a remote policy owned by this runner."""
        close = getattr(self.policy, "close", None)
        if callable(close):
            close()

    def run_loop(
        self,
        steps: int,
        calibrations: dict[str, CameraCalibration] | None = None,
        *,
        audio_mel: np.ndarray | None = None,
        hold_on_exit: bool = True,
    ) -> dict[str, Any]:
        """Execute deadline-paced closed-loop control at ``self.hz`` and report realized timing."""
        period = 1.0 / max(self.hz, 1e-3)
        t_start = time.perf_counter()
        last_act = None
        commands_sent = 0
        faulted = False
        try:
            for idx in range(int(steps)):
                last_act = self.step_once(calibrations=calibrations, audio_mel=audio_mel)
                commands_sent += 1
                target_next = t_start + (idx + 1) * period
                rem = target_next - time.perf_counter()
                if rem > 0.0:
                    time.sleep(rem)
        except BaseException:
            faulted = True
            raise
        finally:
            if faulted:
                # On any safety/telemetry fault, issue target-free termination only — NEVER hold on a rejected state!
                term_fn = getattr(self.arm, "terminate_motion", None)
                if callable(term_fn):
                    try:
                        term_fn()
                    except Exception:
                        pass
            elif hold_on_exit and commands_sent > 0:
                stop_fn = getattr(self.arm, "stop_motion", None)
                if callable(stop_fn):
                    stop_fn(hold=not _is_cartesian_policy(self.policy))
        elapsed = max(1e-6, time.perf_counter() - t_start)
        return {
            "steps": int(steps),
            "target_hz": self.hz,
            "measured_hz": round(int(steps) / elapsed, 2),
            "last_action": last_act,
        }

    @property
    def prediction_steps(self) -> int | None:
        """Actions predicted per model call, or ``None`` before inference."""
        return self.executor.chunk_size

    @property
    def execution_steps(self) -> int | None:
        """Actions executed per prediction, or ``None`` before inference."""
        return self.executor.execute_steps


def _real_action(
    policy: Any,
    action: np.ndarray,
    *,
    station_max_width_m: float = 0.085,
) -> np.ndarray:
    """Convert a policy action's gripper channel(s) into symmetric `[-1, 1]` (`-1=closed, +1=open`)."""
    command = np.asarray(action, dtype=np.float32).copy()
    if bool(getattr(policy, "gripper_qpos", False)):
        maximum = float(policy.config.gripper_max_m)
        if maximum <= 0.0:
            raise ValueError("Pi0.5 gripper_max_m must be positive")
        opening = float(np.clip(command[-1], 0.0, maximum))
        command[-1] = 2.0 * opening / maximum - 1.0
        return command

    meta = getattr(policy, "metadata", None) or {}
    unit = str(meta.get("gripper_action_unit", "symmetric_open")).strip().lower()
    if unit in ("symmetric_open", "symmetric", ""):
        command[-1] = float(np.clip(command[-1], -1.0, 1.0))
        return command
    if unit == "width_m":
        max_m = float(meta.get("gripper_max_width_m", station_max_width_m))
        if max_m <= 0.0:
            raise ValueError("metadata.gripper_max_width_m must be positive")
        opening = float(np.clip(command[-1], 0.0, max_m))
        command[-1] = 2.0 * opening / max_m - 1.0
        return command
    if unit == "robotiq_driver_rad":
        max_rad = float(meta.get("gripper_max_rad", 0.8))
        if max_rad <= 0.0:
            raise ValueError("metadata.gripper_max_rad must be positive")
        open_frac = 1.0 - float(np.clip(command[-1] / max_rad, 0.0, 1.0))
        command[-1] = 2.0 * open_frac - 1.0
        return command
    raise ValueError(f"Unsupported policy metadata gripper_action_unit={unit!r}")


def _to_cartesian_delta_command(
    policy: Any,
    action: np.ndarray,
    ee_to_base: np.ndarray | None,
) -> np.ndarray:
    """Convert either 7D `delta` or 8D `absolute` EEF target into a 7D base-frame Cartesian delta."""
    rep = str(getattr(policy, "representation", "delta") or "delta")
    if rep == "delta":
        return np.asarray(action, dtype=np.float32).reshape(7)
    if rep != "absolute":
        raise NotImplementedError(f"Unsupported Cartesian representation {rep!r}")
    if ee_to_base is None:
        raise ValueError("Absolute Cartesian EEF policy requires live ee_to_base pose from arm")
    row = np.asarray(action, dtype=np.float32).reshape(8)
    cur_pose = np.asarray(ee_to_base, dtype=np.float64).reshape(4, 4)
    dpos = row[:3].astype(np.float64) - cur_pose[:3, 3]
    r_target = quat_xyzw_to_matrix(row[3:7]).astype(np.float64)
    drot = matrix_to_rotvec(r_target @ cur_pose[:3, :3].T).astype(np.float64)
    return np.array([dpos[0], dpos[1], dpos[2], drot[0], drot[1], drot[2], float(row[7])], dtype=np.float32)


def _is_cartesian_policy(policy: Any) -> bool:
    return str(getattr(policy, "space", "")) == "ee"


def _validate_runner_policy(policy: Any, identity: Any, arm: Any) -> None:
    space = str(getattr(policy, "space", getattr(identity, "space", "joint")) or "joint")
    rep = str(getattr(policy, "representation", getattr(identity, "representation", "absolute")) or "absolute")
    act_dim = int(getattr(getattr(policy, "config", None), "action_dim", 0))
    obs_dim = int(getattr(getattr(policy, "config", None), "observation_dim", 0))
    if space == "ee":
        if rep not in ("delta", "absolute"):
            raise NotImplementedError(
                f"real-world Cartesian execution requires representation='delta' or 'absolute'; got {rep!r}"
            )
        if rep == "delta" and act_dim not in (0, 7):
            raise ValueError(f"Cartesian delta policy must emit 7D actions; got {act_dim}D")
        if rep == "absolute" and act_dim not in (0, 8):
            raise ValueError(f"Cartesian absolute policy must emit 8D actions; got {act_dim}D")
        if not callable(getattr(arm, "send_cartesian_delta", None)):
            raise NotImplementedError(
                "real-world Cartesian execution requires an arm implementing send_cartesian_delta"
            )
        return
    if space != "joint":
        raise NotImplementedError(f"Unsupported policy action space {space!r}")
    if rep != "absolute":
        raise NotImplementedError(
            f"real-world joint execution requires representation='absolute'; got {rep!r}"
        )
    # Match physical arm dimension when inspecting a standard mock/live arm
    arm_cls_name = type(arm).__name__.lower()
    expected_act = 14 if "aloha" in arm_cls_name else (8 if ("franka" in arm_cls_name or "flexiv" in arm_cls_name) else 0)
    if expected_act and act_dim and act_dim != expected_act:
        raise ValueError(
            f"Arm {type(arm).__name__} requires {expected_act}D joint actions, "
            f"but policy declares {act_dim}D"
        )
    if expected_act and obs_dim and obs_dim != expected_act:
        raise ValueError(
            f"Arm {type(arm).__name__} provides {expected_act}D joint+gripper state, "
            f"but policy declares {obs_dim}D"
        )


def _default(value: Any, default: Any) -> Any:
    return default if value is None else value
