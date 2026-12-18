"""Successful episode recording for Bench collection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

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
    impacts = result.get("impacts", [])
    impulses = impulse_payload(result["events"], impacts)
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
        **impact_export(impacts),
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
            name = f"ep_{index:04d}_sim2real_qa.jpg"
            _write_qa_card(capture, out_dir / "visuals" / name)


def _write_qa_card(capture, path: Path) -> None:
    """Save aligned camera and peak-contact tactile frames."""
    idx, pads = _qa_frames(capture)
    row = []
    for frame in [capture.scene[idx], capture.wrist[idx], *pads]:
        height, width = frame.shape[:2]
        size = (max(1, round(240 * width / height)), 240)
        tile = Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR)
        row.append(np.asarray(tile))
    Image.fromarray(np.concatenate(row, axis=1)).save(path, quality=92)


def _qa_frames(capture):
    from .multimodal_sensors import compute_tactile_diff_u8

    if not capture.depth_left or not capture.depth_right:
        return int(len(capture.scene) * 0.42), []
    depths = zip(capture.depth_left, capture.depth_right)
    peaks = [max(left.max(), right.max()) for left, right in depths]
    idx = int(np.argmax(peaks))
    gain = capture.contract.get("tactile_diff_gain", 2.0)
    fingers = (capture.tactile_left, capture.tactile_right)
    raw = [f[idx] for f in fingers]
    diff = [compute_tactile_diff_u8(f[idx], f[0], gain) for f in fingers]
    return idx, raw + diff


def impulse_payload(custom_events: Iterable, impacts: Iterable) -> list:
    """Merge authored events and contact impacts in causal time order."""
    events = list(custom_events)
    events.extend(
        (float(event.time_s), float(event.energy_j), str(event.kind))
        for event in impacts
    )
    return sorted(events, key=lambda event: event[0])


def impact_export(impacts: Iterable) -> dict[str, str]:
    """Build the optional NPZ sidecar without adding an empty export key."""
    records = [
        {
            "time": float(event.time_s),
            "energy": float(event.energy_j),
            "kind": str(event.kind),
            "source": str(event.source),
            "pair": str(event.pair_id),
            "closing": float(event.closing_speed_m_s),
            "slip": float(event.slip_speed_m_s),
        }
        for event in impacts
    ]
    if not records:
        return {}
    return {"impact_events_json": json.dumps(records, ensure_ascii=False)}


def enable_contact_audio(env: Any) -> None:
    """Enable the optional observer on a Bench environment when supported."""
    enable = getattr(env, "enable_contact_audio", None)
    if enable is not None:
        enable()


def read_contact_audio(env: Any, env_id: int = 0) -> tuple[list, float]:
    """Drain observer outputs, failing closed when audio is not enabled."""
    drain = getattr(env, "drain_contact_audio", None)
    if drain is None:
        return [], 0.0
    return drain(env_id)
