"""Minimal MP4 writing shared by collection and evaluation tools."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def write_mp4(
    frames: list[np.ndarray],
    output: Path,
    fps: float = 30.0,
) -> None:
    """Writes RGB frames through ffmpeg without changing their order."""
    if not frames:
        return
    height, width, _ = frames[0].shape
    output.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        _ffmpeg_command(output, width, height, fps),
        stdin=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        _write_frames(process.stdin, frames)
    finally:
        process.stdin.close()
    code = process.wait()
    if code != 0:
        raise RuntimeError(
            f"ffmpeg failed writing {output} with exit code {code}"
        )


def _ffmpeg_command(
    output: Path,
    width: int,
    height: int,
    fps: float,
) -> list[str]:
    executable = _ffmpeg_executable()
    return [
        executable,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(output),
    ]


def _ffmpeg_executable() -> str:
    import shutil

    return shutil.which("ffmpeg") or _imageio_ffmpeg()


def _imageio_ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _write_frames(
    stream: object,
    frames: list[np.ndarray],
) -> None:
    for frame in frames:
        pixels = np.ascontiguousarray(frame, dtype=np.uint8)
        stream.write(memoryview(pixels).cast("B"))
