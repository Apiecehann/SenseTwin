"""Dataset-compatible HDF5 output for Sim2Real Bench collection."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

import h5py
import numpy as np
from PIL import Image

from sensetwin.envs.sim2real_bench.collector_schema import (
    episode_meta,
    manifest,
)
from sensetwin.envs.sim2real_bench.collector_hdf5_sensors import (
    write_sensors,
)

@dataclass(slots=True)
class EpisodeCapture:
    """One episode's synchronized model observations."""

    contract: dict = field(default_factory=dict)
    proprio_extra: list[np.ndarray] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    scene: list[np.ndarray] = field(default_factory=list)
    wrist: list[np.ndarray] = field(default_factory=list)
    wrist_left: list[np.ndarray] = field(default_factory=list)
    wrist_right: list[np.ndarray] = field(default_factory=list)
    pointcloud: list[np.ndarray] = field(default_factory=list)
    tactile_left: list[np.ndarray] = field(default_factory=list)
    tactile_right: list[np.ndarray] = field(default_factory=list)
    depth_left: list[np.ndarray] = field(default_factory=list)
    depth_right: list[np.ndarray] = field(default_factory=list)
    quad_rgb: dict[str, list[np.ndarray]] = field(default_factory=dict)
    quad_depth: dict[str, list[np.ndarray]] = field(default_factory=dict)
    jaw_force: list[np.ndarray] = field(default_factory=list)
    contact_aux: list[np.ndarray] = field(default_factory=list)
    render: dict[str, Any] = field(default_factory=dict)

    def add_cameras(
        self,
        sensed: dict[str, dict[str, Any]],
        env_id: int,
    ) -> None:
        """Adds the configured scene and wrist RGB frames."""
        index = int(env_id)
        self.scene.append(
            np.asarray(
                sensed["camera:scene"]["values"][index],
                dtype=np.uint8,
            ).copy()
        )
        if "camera:wrist" in sensed:
            self.wrist.append(
                np.asarray(
                    sensed["camera:wrist"]["values"][index],
                    dtype=np.uint8,
                ).copy()
            )
            return
        left = np.asarray(
            sensed["camera:wrist_left"]["values"][index],
            dtype=np.uint8,
        )
        right = np.asarray(
            sensed["camera:wrist_right"]["values"][index],
            dtype=np.uint8,
        )
        self.wrist_left.append(left.copy())
        self.wrist_right.append(right.copy())
        combined = np.concatenate([right, left], axis=1)
        self.wrist.append(
            np.asarray(
                Image.fromarray(combined).resize(
                    (left.shape[1], left.shape[0]),
                    Image.Resampling.BILINEAR,
                ),
                dtype=np.uint8,
            ).copy()
        )

    def add_tactile(
        self,
        snapshot: dict[str, Any],
        *,
        include_quad: bool = False,
    ) -> None:
        """Adds dual-pad and optional ALOHA quad-pad tactile frames."""
        left = snapshot["left"]
        right = snapshot["right"]
        self.tactile_left.append(left.frame.rgb.copy())
        self.tactile_right.append(right.frame.rgb.copy())
        self.depth_left.append(
            left.diagnostics.depth_m[..., None].copy()
        )
        self.depth_right.append(
            right.diagnostics.depth_m[..., None].copy()
        )
        pads = snapshot.get("pads", {}) if include_quad else {}
        for name, pad in pads.items():
            self.quad_rgb.setdefault(name, []).append(
                pad.frame.rgb.copy()
            )
            self.quad_depth.setdefault(name, []).append(
                pad.diagnostics.depth_m[..., None].copy()
            )

def write_episode(
    hf: h5py.File,
    capture: EpisodeCapture,
    *,
    index: int,
    task: Any,
    tactile_type: str,
    control_hz: int,
    metrics: dict[str, Any],
    spec: Any,
    audio_mel: np.ndarray,
    impulses: int,
) -> None:
    """Writes one successful episode with the established schema."""
    group = hf.create_group(f"episode_{index:04d}")
    states = np.asarray(np.stack(capture.states), dtype=np.float32)
    actions = np.asarray(np.stack(capture.actions), dtype=np.float32)
    timestamps = (
        np.arange(len(states), dtype=np.float64) / float(control_hz)
    )
    group.create_dataset(
        "observation.state",
        data=states,
        compression="gzip",
        compression_opts=1,
    )
    group.create_dataset(
        "action",
        data=actions,
        compression="gzip",
        compression_opts=1,
    )
    group.create_dataset("timestamp", data=timestamps)
    _write_images(group, capture)
    write_sensors(group, capture, audio_mel, timestamps)
    group.attrs["meta"] = json.dumps(
        episode_meta(
            index,
            task,
            tactile_type,
            len(states),
            control_hz,
            metrics,
            spec,
            impulses,
            render=capture.render,
        ) | ({"sim2real_contract": capture.contract} if capture.contract else {}),
        ensure_ascii=False,
    )
    document = json.dumps(
        manifest(
            task,
            tactile_type,
            int(states.shape[1]),
            int(actions.shape[1]),
            index + 1,
            render=capture.render,
        ) | ({"sim2real_contract": capture.contract} if capture.contract else {}),
        sort_keys=True,
    )
    hf.attrs["manifest"] = document
    if "meta" not in hf:
        hf.create_group("meta")
    hf["meta"].attrs["manifest"] = document
    hf.flush()


def _write_images(
    group: h5py.Group,
    capture: EpisodeCapture,
) -> None:
    for name, frames in (
        ("observation.images.scene", capture.scene),
        ("observation.images.wrist", capture.wrist),
        ("observation.images.wrist_left", capture.wrist_left),
        ("observation.images.wrist_right", capture.wrist_right),
    ):
        if frames:
            group.create_dataset(
                name,
                data=np.stack(frames),
                compression="gzip",
                compression_opts=1,
            )
