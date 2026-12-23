"""Successful episode recording for Bench collection."""

from __future__ import annotations

import json
from dataclasses import asdict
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
    impacts = result["impacts"]
    impulses = impulse_payload(result["events"], impacts)
    recording = checked_recording(task, result)
    if recording is not None:
        from .strict_recording import OUTPUTS

        outputs = getattr(task, "strict_outputs", OUTPUTS)
        capture.contract = dict(
            capture.contract, strict_receiver=True,
            strict_features="features" in outputs,
        )
        audio = recording.patches
    else:
        audio = _legacy_audio(task, result, impulses)
    _save_driver(result, driver_dir, index, impulses, task)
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
    _write_visuals(capture, out_dir, index)


def checked_recording(task, result):
    recording = result.get("recording")
    if getattr(task, "strict_calibration", None) is not None:
        _check_frames(recording, result)
    return recording


def _check_frames(recording, result):
    if recording is None:
        raise ValueError("missing strict recording")
    if recording.frames != len(result["times"]):
        raise ValueError("incomplete strict recording")


def _legacy_audio(task, result, impulses):
    return synthesize_fast_audio_mel(
        task.audio_meta,
        impulses,
        task.duration_s,
        len(result["times"]),
        int(result["seed"]),
        impacts=result["impacts"],
        friction=result["friction"],
    )


def _save_driver(result, driver_dir, index, impulses, task):
    times = result["times"]
    forces = result["forces"]
    speeds = result["speeds"]
    activities = result["activities"]
    impacts = result["impacts"]
    friction = result["friction"]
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
        audio_seed=int(result["seed"]),
        friction_json=friction_json(friction),
    )


def _write_visuals(capture, out_dir, index):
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


def _strike_faces(event):
    if hasattr(event, "surfaces"):
        return {"surfaces": event.surfaces}
    return {}


def impact_export(impacts: Iterable) -> dict[str, str]:
    """Build the optional NPZ sidecar without adding an empty export key."""
    records = [
        {
            "time": float(event.time_s),
            "energy": float(event.energy_j),
            "kind": str(event.kind),
            "source": str(event.source),
            "pair": str(event.pair_id),
            **_strike_faces(event),
            "position_m": event.position_m,
            "closing": float(event.closing_speed_m_s),
            "slip": float(event.slip_speed_m_s),
        }
        for event in impacts
    ]
    if not records:
        return {}
    return {"impact_events_json": json.dumps(records, ensure_ascii=False)}


def friction_json(records: Iterable) -> str:
    """Serialize sparse per-pair work without a pickle dependency."""
    return json.dumps([asdict(row) for row in records], allow_nan=False)
