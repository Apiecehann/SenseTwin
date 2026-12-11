"""30 Hz action-chunking real-world deployment loop for trained SenseTwin checkpoints."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any
import time
import numpy as np
import torch

from real_world.aligner import SenseTwinObservationAligner
from real_world.interfaces import RealRGBDCamera, RealRobotArm, RealTactileSensor
from real_world.specs import CameraCalibration, RealObservationFrame
from sensetwin.learning.policies.checkpoint import identity_of, load_checkpoint, load_policy
from sensetwin.learning.policies.encoders import CAMERA_GROUP


class RealWorldPolicyRunner:
    """Executes a trained SenseTwin policy (`act`, `dp`, `dp3`, `ode`, `vla_wam`) on physical hardware at `hz`."""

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
    ) -> None:
        ckpt_path = Path(checkpoint_path)
        self.payload = load_checkpoint(ckpt_path)
        self.identity = identity_of(self.payload)
        self.policy = load_policy(ckpt_path, device=device)
        self.device = torch.device(device)
        self.arm = arm
        self.cameras = cameras or {}
        self.tactile_pads = tactile_pads or {}
        self.aligner = aligner or SenseTwinObservationAligner.from_checkpoint_payload(self.payload)
        self.hz = float(hz)
        self._chunk_queue: deque[np.ndarray] = deque()
        self._warned_state_dim = False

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
        tac = {name: sensor.read_tactile_rgb() for name, sensor in self.tactile_pads.items()}
        return RealObservationFrame(
            timestamp_s=time.monotonic(),
            joint_pos=q,
            gripper_width=grip,
            rgb=rgb,
            depth_m=depth,
            tactile_rgb=tac,
            jaw_wrench_6d=jaw_wrench_6d,
            audio_mel=audio_mel,
        )

    def build_policy_inputs(
        self, aligned: dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
        """Pack an aligned real-world frame into `(observation_dict, sensed_dict)` matching `policy.act(...)`."""
        raw_state = np.asarray(aligned["observation.state"], dtype=np.float32).ravel()
        obs_dim = int(self.policy.config.observation_dim)
        if len(raw_state) != obs_dim and not self._warned_state_dim:
            import warnings

            warnings.warn(
                f"Real-world state dim ({len(raw_state)}) != checkpoint observation_dim ({obs_dim}); "
                "re-collect with `--state-mode real8` to avoid zero-padding mismatch on physical hardware.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_state_dim = True
        if len(raw_state) < obs_dim:
            padded = np.zeros((obs_dim,), dtype=np.float32)
            padded[: len(raw_state)] = raw_state
            raw_state = padded
        elif len(raw_state) > obs_dim:
            raw_state = raw_state[:obs_dim]

        groups = self.policy.groups or ("policy",)
        obs_dict: dict[str, torch.Tensor] = {}
        if len(groups) == 1:
            obs_dict[groups[0]] = torch.from_numpy(raw_state).unsqueeze(0).to(self.device)
        else:
            # Split state vector evenly/deterministically when multiple flat groups were recorded
            obs_dict[groups[0]] = torch.from_numpy(raw_state).unsqueeze(0).to(self.device)
            for g in groups[1:]:
                obs_dict[g] = torch.zeros((1, 0), dtype=torch.float32, device=self.device)

        sensors_cfg = self.policy.sensors
        if not sensors_cfg.has_sensors:
            return obs_dict, None

        by_group: dict[str, list[torch.Tensor]] = {}
        for entry in sensors_cfg.effective_encoders():
            grp = entry.group
            src = entry.source
            if grp == CAMERA_GROUP:
                img = aligned["images"].get(src)
                if img is None:
                    raise KeyError(f"Checkpoint requires camera view {src!r}, missing from aligned['images']")
                t = torch.from_numpy(np.array(img, dtype=np.uint8, copy=True)).to(self.device)  # (H, W, 3)
            else:
                key = f"{grp}:{src}"
                arr = aligned["sensors"].get(key)
                if arr is None:
                    raise KeyError(f"Checkpoint requires sensor {key!r}, missing from aligned['sensors']")
                raw = np.asarray(arr)
                if raw.ndim == 2:
                    # e.g. PointCloud (N, 6) -> (N, 1, 6), or Audio Mel (64, F) -> (64, F, 1)
                    if raw.shape[-1] == int(entry.in_chans):
                        raw = raw[:, None, :]
                    else:
                        raw = raw[:, :, None]
                t = torch.from_numpy(np.array(raw, copy=True)).to(self.device)
            by_group.setdefault(grp, []).append(t)

        sensed = {grp: torch.stack(items, dim=0).unsqueeze(0) for grp, items in by_group.items()}
        return obs_dict, sensed

    def step_once(
        self,
        calibrations: dict[str, CameraCalibration] | None = None,
        *,
        audio_mel: np.ndarray | None = None,
    ) -> np.ndarray:
        """Capture one frame, query the policy when the chunk buffer empties, and command the arm."""
        obs = self.capture_observation(audio_mel=audio_mel)
        aligned = self.aligner.align_frame(obs, calibrations=calibrations)
        if not self._chunk_queue:
            obs_dict, sensed_dict = self.build_policy_inputs(aligned)
            chunk = self.policy.act(obs_dict, sensed=sensed_dict)[0].detach().cpu().numpy()
            for act in chunk:
                self._chunk_queue.append(np.asarray(act, dtype=np.float32))
        action = self._chunk_queue.popleft()
        self.arm.send_action(action)
        return action

    def run_loop(
        self,
        steps: int,
        calibrations: dict[str, CameraCalibration] | None = None,
        *,
        audio_mel: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Execute deadline-paced closed-loop control at `self.hz` and report realized timing."""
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
