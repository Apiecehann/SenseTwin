"""Preview video and camera resolution helpers for Bench tasks."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from sensetwin.envs.sim2real_bench.aloha_workcell import (
    ALOHA2_CAMERA_EYE,
    ALOHA2_CAMERA_FOV,
    ALOHA2_CAMERA_LOOKAT,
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


def resolve_task_camera(
    task: Any,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    float,
]:
    """Returns the task's studio camera."""
    if task.robot_mode == "aloha_bimanual":
        lookat = ALOHA2_CAMERA_LOOKAT
        if task.camera_lookat is not None:
            lookat = (
                0.38,
                task.camera_lookat[1],
                max(0.15, task.camera_lookat[2] + 0.04),
            )
        return (
            ALOHA2_CAMERA_EYE,
            lookat,
            max(float(task.camera_fov), ALOHA2_CAMERA_FOV),
        )
    eye = task.camera_eye or (1.28, -0.20, 0.70)
    lookat = task.camera_lookat or (0.38, 0.0, 0.14)
    return eye, lookat, float(task.camera_fov)
