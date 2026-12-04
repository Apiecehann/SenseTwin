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
from real_world.specs import CameraCalibration, RealObservationFrame
from sensetwin.learning.policies.checkpoint import (
    identity_of,
    load_checkpoint,
    load_policy,
)
from sensetwin.learning.policies.chunk_execution import ActionPrefixExecutor
from sensetwin.learning.policies.interfaces import as_action_chunk
from sensetwin.sensors.tactile.tactile_frame import TactileFrame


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
    ) -> None:
        ckpt_path = Path(checkpoint_path)
        payload = load_checkpoint(ckpt_path)
        policy = load_policy(ckpt_path, device=device)
        self._configure(
            payload,
            identity_of(payload),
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
        _reject_remote_eef(policy)
        self.device = torch.device(device)
        self.arm = arm
        self.cameras = _default(cameras, {})
        self.tactile_pads = _default(tactile_pads, {})
        self.aligner = _default(
            aligner,
            SenseTwinObservationAligner(),
        )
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
        q, grip, _ = self.arm.read_state()
        rgb, depth = {}, {}
        for name, cam in self.cameras.items():
            c_rgb, c_dep = cam.read_rgbd()
            rgb[name] = c_rgb
            depth[name] = c_dep
        tactile = {
            name: TactileFrame(rgb=sensor.read_tactile_rgb())
            for name, sensor in self.tactile_pads.items()
        }
        return RealObservationFrame(
            timestamp_s=time.monotonic(),
            joint_pos=q,
            gripper_width=grip,
            rgb=rgb,
            depth_m=depth,
            tactile=tactile,
            jaw_wrench_6d=jaw_wrench_6d,
            audio_mel=audio_mel,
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
        action = self.executor.action(1)[0].detach().cpu().numpy()
        action = _real_action(self.policy, action)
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
    ) -> dict[str, Any]:
        """Execute deadline-paced closed-loop control at ``self.hz`` and report realized timing."""
        period = 1.0 / max(self.hz, 1e-3)
        t_start = time.perf_counter()
        last_act = None
        for idx in range(int(steps)):
            last_act = self.step_once(calibrations=calibrations, audio_mel=audio_mel)
            target_next = t_start + (idx + 1) * period
            rem = target_next - time.perf_counter()
            if rem > 0.0:
                time.sleep(rem)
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


def _real_action(policy: Any, action: np.ndarray) -> np.ndarray:
    """Converts a remote action row to the real arm's command units."""
    command = np.asarray(action, dtype=np.float32).copy()
    if not bool(getattr(policy, "gripper_qpos", False)):
        return command
    maximum = float(policy.config.gripper_max_m)
    if maximum <= 0.0:
        raise ValueError("Pi0.5 gripper_max_m must be positive")
    opening = np.clip(command[-1], 0.0, maximum)
    command[-1] = 2.0 * opening / maximum - 1.0
    return command


def _reject_remote_eef(policy: Any) -> None:
    if str(getattr(policy, "space", "")) == "ee":
        raise NotImplementedError(
            "real-world Pi0.5 delta_eef execution is not supported"
        )


def _default(value: Any, default: Any) -> Any:
    return default if value is None else value
