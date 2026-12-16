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
    v2 = bool(capture.contract.get("collection_split"))
    duration = len(times) / control_hz if v2 else task.duration_s
    driver_fields = {}
    if v2:
        from .collector_audio import _worldsonus_available
        backend = "worldsonus" if _worldsonus_available() else "analytic"
        result["metrics"]["collection_v2"]["audio_backend"] = backend
        driver_fields = dict(impulse_labels=np.array([x[2] for x in impulses], dtype=str),
                             episode_seed=result["seed"], audio_backend=backend)
    audio = synthesize_fast_audio_mel(
        task.audio_meta,
        times,
        forces,
        speeds,
        activities,
        impulses,
        duration,
        len(times),
        int(result["seed"]),
    )
    if capture.contract.get("collection_split"):
        if (audio.shape not in ((len(times), 64, 16), (len(times), 64, 16, 1))
                or not np.isfinite(audio).all()):
            raise ValueError("invalid 30 Hz audio features: not writing demonstration")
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
        duration_s=np.asarray([duration], dtype=np.float64),
        **driver_fields,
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
    if capture.contract.get("collection_split"):
        from .collection_evidence import verify_written
        # Contact driver activity and simulator fill fraction disclose hidden
        # variables. Keep them for QA outside the policy observation tree.
        episode = writer[f"episode_{index:04d}"]
        episode.require_group("assessment")
        episode.move("observation.sensors/diagnostics:contact_aux", "assessment/contact_aux")
        verify_written(writer, index, len(times), result["seed"])
    if capture.scene:
        last = capture.scene[len(capture.scene) // 2]
        Image.fromarray(last).save(
            out_dir / "visuals" / f"ep_{index:04d}_mid.png"
        )


        if capture.wrist:
            _write_qa_card(capture, out_dir / "visuals" / f"ep_{index:04d}_sim2real_qa.jpg")


def _write_qa_card(capture, path: Path) -> None:
    """Save aligned scene, wrist, and peak-contact raw/difference tactile frames."""
    idx = min(len(capture.scene) - 1, int(len(capture.scene) * 0.42))
    pads = []
    if capture.depth_left and capture.depth_right:
        from .tactile_diff import compute_tactile_diff_u8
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


from sensetwin.envs.sim2real_bench.contact_impacts import (
    detect_contact_impacts as _impact_events,
    impact_event as _impact_event,
    is_impact as _is_impact,
)
