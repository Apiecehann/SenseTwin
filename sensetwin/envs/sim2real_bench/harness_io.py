"""Preview video and camera resolution helpers for Bench tasks."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
from typing import Any

import numpy as np

from sensetwin.envs.sim2real_bench.aloha_workcell import (
    ALOHA2_CAMERA_EYE,
    ALOHA2_CAMERA_FOV,
    ALOHA2_CAMERA_LOOKAT,
)


from sensetwin.sensors.presets.calibration import (
    LAB_REAL2SIM_SCENE_EYE, LAB_REAL2SIM_SCENE_LOOKAT, LAB_REAL2SIM_SCENE_UP, REALSENSE_D435I_FOV_DEG,
)


class Mp4PipeWriter:
    """Streams RGB frames to an H.264 file through ffmpeg."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: int = 30,
    ) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = (
            __import__("shutil").which("ffmpeg")
            or __import__("imageio_ffmpeg").get_ffmpeg_exe()
        )
        command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
        )
        self.frames = 0

    def write(self, rgb: np.ndarray) -> None:
        """Writes one RGB frame."""
        assert self.proc.stdin is not None
        frame = np.ascontiguousarray(rgb, dtype=np.uint8)
        self.proc.stdin.write(frame.tobytes())
        self.frames += 1

    def close(self) -> None:
        """Closes the pipe and checks ffmpeg's status."""
        if self.proc.stdin:
            self.proc.stdin.close()
        result = self.proc.wait()
        if result != 0:
            raise RuntimeError(
                f"ffmpeg failed writing {self.path} (code {result})"
            )


def resolve_task_camera_with_up(
    task: Any,
    camera_profile: str = "auto",
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], float]:
    """Return `(eye, lookat, up, fov_deg)`.

    When `camera_profile == "lab_real2sim"` (or env `SENSETWIN_CAMERA_PROFILE=lab_real2sim`) on Franka tasks,
    returns the exact hand-eye calibrated lab RealSense D435i pose & FOV (`assets/franka_fr3/handeye/`).
    """
    if os.environ.get("SENSETWIN_COLLECT_CONTACTS") == "1":
        from .multimodal.rig import EYE, FOV, LOOK, UP

        return EYE, LOOK, UP, FOV
    prof = str(camera_profile or "auto").lower().strip()
    if prof == "auto":
        prof = os.environ.get("SENSETWIN_CAMERA_PROFILE", "lab_real2sim").lower().strip()
    if task.robot_mode == "aloha_bimanual":
        if task.use_task_camera_for_aloha:
            return task.camera_eye, task.camera_lookat, task.camera_up or (0.0, 0.0, 1.0), float(task.camera_fov)
        eye = ALOHA2_CAMERA_EYE
        lookat = ALOHA2_CAMERA_LOOKAT
        if task.camera_lookat is not None:
            lookat = (0.38, task.camera_lookat[1], max(0.15, task.camera_lookat[2] + 0.04))
        fov = max(float(task.camera_fov), ALOHA2_CAMERA_FOV)
        return eye, lookat, (0.0, 0.0, 1.0), fov
    if prof in ("lab_real2sim", "real", "handeye"):
        return (
            tuple(float(v) for v in LAB_REAL2SIM_SCENE_EYE),
            tuple(float(v) for v in LAB_REAL2SIM_SCENE_LOOKAT),
            tuple(float(v) for v in LAB_REAL2SIM_SCENE_UP),
            float(REALSENSE_D435I_FOV_DEG),
        )
    eye = task.camera_eye or (1.28, -0.20, 0.70)
    lookat = task.camera_lookat or (0.38, 0.0, 0.14)
    up = task.camera_up or (0.0, 0.0, 1.0)
    return eye, lookat, up, float(task.camera_fov)


def resolve_task_camera(task: Any) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Return studio camera `(eye, lookat, fov_deg)` (backward-compatible wrapper)."""
    eye, lookat, _, fov = resolve_task_camera_with_up(task, camera_profile="auto")
    return eye, lookat, fov
