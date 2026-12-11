"""Successful episode recording for Bench collection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sensetwin.envs.sim2real_bench.collector_audio import (
    synthesize_fast_audio_mel,
)
from sensetwin.envs.sim2real_bench.collector_hdf5 import write_episode


def record_success(
    writer: Any,
    task: Any,
    result: dict[str, Any],
    *,
    index: int,
    control_hz: int,
    driver_dir: Path,
    out_dir: Path,
    tactile_type: str,
) -> None:
    """Synthesizes the driver, then writes one HDF5 episode."""
    capture = result["capture"]
    times = result["times"]
    forces = result["forces"]
    speeds = result["speeds"]
    activities = result["activities"]
    impulses = list(result["events"])
    impulses.extend(_impact_events(times, forces, speeds))
    impulses.sort(key=lambda item: item[0])
    audio = synthesize_fast_audio_mel(
        task.audio_meta,
        times,
        forces,
        speeds,
        activities,
        impulses,
        task.duration_s,
        len(times),
        int(result["seed"]),
    )
    np.savez(
        driver_dir / f"ep_{index:04d}_driver.npz",
        times=times,
        force_n=forces,
        speed_m_s=speeds,
        activity=activities,
        impulse_times=np.asarray(
            [item[0] for item in impulses],
            dtype=np.float64,
        ),
        impulse_energy_j=np.asarray(
            [item[1] for item in impulses],
            dtype=np.float64,
        ),
        duration_s=np.asarray([task.duration_s], dtype=np.float64),
    )
    write_episode(
        writer,
        capture,
        index=index,
        task=task,
        tactile_type=tactile_type,
        control_hz=control_hz,
        metrics=result["metrics"],
        spec=result["spec"],
        audio_mel=audio,
        impulses=len(impulses),
    )
    if capture.scene:
        last = capture.scene[len(capture.scene) // 2]
        Image.fromarray(last).save(
            out_dir / "visuals" / f"ep_{index:04d}_mid.png"
        )


        if capture.wrist:
            _write_qa_card(capture, out_dir / "visuals" / f"ep_{index:04d}_sim2real_qa.jpg")


def _write_qa_card(capture, path: Path) -> None:
    """Save aligned scene, wrist, and peak-contact raw/difference tactile frames."""
    from .multimodal_sensors import compute_tactile_diff_u8

    idx = min(len(capture.scene) - 1, int(len(capture.scene) * 0.42))
    pads = []
    if capture.depth_left and capture.depth_right:
        peaks = (max(float(l.max()), float(r.max())) for l, r in zip(capture.depth_left, capture.depth_right))
        idx = int(np.argmax(list(peaks)))
        fingers = (capture.tactile_left, capture.tactile_right)
        pads = [f[idx] for f in fingers] + [
            compute_tactile_diff_u8(f[idx], f[0], capture.contract.get("tactile_diff_gain", 2.0))
            for f in fingers
        ]
    row = []
    for frame in [capture.scene[idx], capture.wrist[idx], *pads]:
        height, width = frame.shape[:2]
        size = (max(1, round(240 * width / height)), 240)
        row.append(np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR)))
    Image.fromarray(np.concatenate(row, axis=1)).save(path, quality=92)


def _impact_events(
    times: np.ndarray,
    forces: np.ndarray,
    speeds: np.ndarray,
) -> list[tuple[float, float, str]]:
    events = []
    delta = np.diff(forces, prepend=0.0)
    last = -1.0
    for index in range(4, len(delta)):
        event = _impact_event(
            delta[index],
            speeds[index],
            forces[index - 1],
            times[index],
            last,
        )
        if event is None:
            continue
        events.append(event)
        last = float(times[index])
    return events


def _impact_event(
    force_delta: float,
    speed: float,
    previous_force: float,
    time_s: float,
    last_time: float,
) -> tuple[float, float, str] | None:
    if not _is_impact(force_delta, speed, previous_force, time_s, last_time):
        return None
    energy = min(
        0.08,
        max(0.002, 0.0018 * force_delta * (0.15 + speed)),
    )
    return float(time_s), float(energy), "contact_impact"


def _is_impact(
    force_delta: float,
    speed: float,
    previous_force: float,
    time_s: float,
    last_time: float,
) -> bool:
    if force_delta <= 2.0:
        return False
    if speed <= 0.025 and previous_force >= 0.25:
        return False
    return time_s - last_time >= 0.12
