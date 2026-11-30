"""30 Hz action-chunking real-world deployment loop for trained SenseTwin checkpoints."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import time
import numpy as np

from real_world.aligner import SenseTwinObservationAligner
from real_world.interfaces import RealRGBDCamera, RealRobotArm, RealTactileSensor
from real_world.specs import CameraCalibration, RealObservationFrame


class RealWorldPolicyRunner:
    """Executes a trained SenseTwin ACT or Diffusion Policy checkpoint on physical hardware at `hz`."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        arm: RealRobotArm,
        cameras: dict[str, RealRGBDCamera],
        tactile_pads: dict[str, RealTactileSensor] | None = None,
        *,
        aligner: SenseTwinObservationAligner | None = None,
        hz: float = 30.0,
        device: str = "cuda",
    ) -> None:
        from sensetwin.learning.policies.checkpoint import load_checkpoint

        self.policy, self.metadata = load_checkpoint(Path(checkpoint_path), device=device)
        self.arm = arm
        self.cameras = cameras
        self.tactile_pads = tactile_pads or {}
        self.aligner = aligner or SenseTwinObservationAligner()
        self.hz = hz
        self._chunk_queue: deque[np.ndarray] = deque()

    def capture_observation(self) -> RealObservationFrame:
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
        )

    def step_once(self, calibrations: dict[str, CameraCalibration] | None = None) -> np.ndarray:
        """Capture one frame, query the policy when the chunk buffer empties, and command the arm."""
        obs = self.capture_observation()
        aligned = self.aligner.align_frame(obs, calibrations=calibrations)
        if not self._chunk_queue:
            chunk = np.asarray(self.policy.predict_aligned(aligned))
            if chunk.ndim == 1:
                self._chunk_queue.append(chunk)
            else:
                for act in chunk:
                    self._chunk_queue.append(act)
        action = self._chunk_queue.popleft()
        self.arm.send_action(action)
        return action
