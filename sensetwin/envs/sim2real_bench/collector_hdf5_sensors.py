"""Sensor datasets for dataset-compatible Bench HDF5 episodes."""

from __future__ import annotations

from typing import Any

import h5py
import numpy as np


def write_sensors(
    group: h5py.Group,
    capture: Any,
    audio_mel: np.ndarray,
    timestamps: np.ndarray,
) -> None:
    """Writes synchronized sensor values using the established layout."""
    root = group.create_group("observation.sensors")
    timing = np.column_stack(
        [timestamps, timestamps, timestamps, np.ones_like(timestamps)]
    ).astype(np.float64)
    pose = np.tile(
        np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            dtype=np.float32,
        ),
        (len(timestamps), 1),
    )
    _write_sensor(
        root,
        "pointcloud_fused:workspace",
        np.stack(capture.pointcloud),
        timing,
        pose,
    )
    if capture.proprio_extra:
        _write_sensor(root, "proprio_extra:arm", np.stack(capture.proprio_extra), timing, pose, compress=False)
    _write_tactile(root, capture, timing, pose)
    _write_sensor(
        root,
        "force:jaw_6d",
        np.asarray(np.stack(capture.jaw_force), dtype=np.float32),
        timing,
        pose,
        compress=False,
    )
    if getattr(capture, "contact_aux", None):
        _write_sensor(
            root,
            "diagnostics:contact_aux",
            np.asarray(np.stack(capture.contact_aux), dtype=np.float32),
            timing,
            pose,
            compress=False,
        )
    mel = audio_mel[..., None] if audio_mel.ndim == 3 else audio_mel
    _write_sensor(
        root,
        "audio:mic",
        np.asarray(mel, dtype=np.float32),
        timing,
        pose,
    )


def _write_tactile(
    root: h5py.Group,
    capture: Any,
    timing: np.ndarray,
    pose: np.ndarray,
) -> None:
    if not capture.tactile_left:
        return
    values = {
        "tactile:pad_left": (capture.tactile_left, np.uint8),
        "tactile:pad_right": (capture.tactile_right, np.uint8),
        "tactile_depth:pad_left": (capture.depth_left, np.float32),
        "tactile_depth:pad_right": (capture.depth_right, np.float32),
    }
    if capture.contract:
        from .tactile_diff import compute_tactile_diff_u8
        for side in ("left", "right"):
            key = f"tactile:pad_{side}"
            frames, dtype = values[key]
            diff = [compute_tactile_diff_u8(f, frames[0], capture.contract["tactile_diff_gain"]) for f in frames]
            values[f"tactile_raw:pad_{side}"] = (frames, dtype)
            values[f"tactile_diff:pad_{side}"] = (diff, dtype)
            if capture.contract["tactile_repr"] == "diff":
                values[key] = (diff, dtype)
    for name, (frames, dtype) in values.items():
        _write_sensor(
            root,
            name,
            np.asarray(np.stack(frames), dtype=dtype),
            timing,
            pose,
        )
    _write_quad(root, capture.quad_rgb, "tactile", timing, pose)
    _write_quad(
        root,
        capture.quad_depth,
        "tactile_depth",
        timing,
        pose,
    )


def _write_quad(
    root: h5py.Group,
    groups: dict[str, list[np.ndarray]],
    prefix: str,
    timing: np.ndarray,
    pose: np.ndarray,
) -> None:
    dtype = np.uint8 if prefix == "tactile" else np.float32
    for name, frames in groups.items():
        _write_sensor(
            root,
            f"{prefix}:{name}",
            np.asarray(np.stack(frames), dtype=dtype),
            timing,
            pose,
        )


def _write_sensor(
    root: h5py.Group,
    key: str,
    values: np.ndarray,
    timing: np.ndarray,
    pose: np.ndarray,
    *,
    compress: bool = True,
) -> None:
    group_name, _, source = key.partition(":")
    group = root.create_group(key)
    group.attrs["spec"] = _spec_json(
        group_name,
        source,
        values,
    )
    options = (
        {"compression": "gzip", "compression_opts": 1}
        if compress
        else {}
    )
    group.create_dataset("values", data=values, **options)
    group.create_dataset("timing", data=timing)
    group.create_dataset("pose", data=pose)


def _spec_json(
    group_name: str,
    source: str,
    values: np.ndarray,
) -> str:
    import json

    return json.dumps(
        {
            "group": group_name,
            "source": source,
            "dtype": str(values.dtype),
            "shape": [int(size) for size in values.shape[1:]],
        },
        sort_keys=True,
    )
