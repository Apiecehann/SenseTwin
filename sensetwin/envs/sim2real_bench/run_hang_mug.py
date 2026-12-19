"""Capture and dub the ceramic mug rolling resistance sweep."""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .hang_mug_materials import ROLLING_MM


def _capture(folder, length, headless):
    from .harness import run_benchmark_task
    from .tasks_3d import task_3d_02_hang_mug

    task = task_3d_02_hang_mug(rolling_mm=length)
    report = run_benchmark_task(
        task, out_dir=folder, seed=0, tactile_type="none",
        headless=headless,
    )
    return report["success"]


def _render(folder, length):
    from .collector_audio import render_driver
    from .tasks_3d import task_3d_02_hang_mug

    task = task_3d_02_hang_mug(rolling_mm=length)
    audio, impact, friction, details = render_driver(
        folder / "contact_driver.npz", task.audio_meta, seed=42,
    )
    tracks = dict(audio=audio, impact=impact, friction=friction)
    np.savez_compressed(folder / "raw.npz", **tracks)
    details.update(rolling_mm=length, episode_seed=0)
    return tracks, details


def _gain(renders):
    peaks = [
        np.abs(track).max()
        for tracks, _ in renders
        for track in tracks.values()
    ]
    peak = float(np.max(peaks))
    if not np.isfinite(peak):
        raise ValueError("Non-finite PBR samples")
    return 10 ** (-3 / 20) / peak if peak else 1.0


def _mux(folder):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg, "-nostdin", "-v", "error", "-y",
            "-i", "video_silent.mp4", "-i", "audio.wav",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-aac_coder", "fast",
            "-movflags", "faststart", "showcase.mp4",
        ],
        cwd=folder, check=True,
    )


def _write(folder, tracks, details, gain, headless):
    for name, data in tracks.items():
        pcm = np.rint(data * gain * 32767).astype(np.int16)
        wavfile.write(folder / f"{name}.wav", details["sample_rate"], pcm)
    record = dict(details, gain=gain)
    (folder / "audio_render.json").write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8",
    )
    if not headless:
        _mux(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rolling-mm", type=float, choices=ROLLING_MM)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    cases = [
        (args.out_dir / str(mm), mm, args.headless)
        for mm in ROLLING_MM
        if args.rolling_mm in (None, mm)
    ]
    # Each native renderer owns its process for a single episode.
    with ProcessPoolExecutor(1, max_tasks_per_child=1) as pool:
        success = [pool.submit(_capture, *case).result() for case in cases]
    renders = [_render(folder, mm) for folder, mm, _ in cases]
    gain = _gain(renders)
    for case, render in zip(cases, renders, strict=True):
        _write(case[0], *render, gain, args.headless)
    return int(not all(success))


if __name__ == "__main__":
    raise SystemExit(main())
