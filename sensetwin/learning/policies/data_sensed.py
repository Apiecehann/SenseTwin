"""Batches of the dataset's explicitly requested sensed arrays."""
from dataclasses import dataclass

import numpy as np
import torch

# Visualization-only / record-only views forbidden from policy 3D geometry training inputs
FORBIDDEN_POLICY_FUSED_VIEWS: frozenset[str] = frozenset({"scene_side", "side", "record"})


@dataclass(frozen=True)
class SensorFrames:
    sources: dict[str, tuple[str, ...]]
    episodes: tuple[dict, ...]

    def take(self, episodes, steps):
        return {group: torch.from_numpy(np.stack([
            np.stack([self.episodes[int(episode)][f"{group}:{source}"].values[int(step)]
                      for source in sources])
            for episode, step in zip(episodes, steps, strict=True)]))
                for group, sources in self.sources.items()}

    def subset(self, episodes):
        return SensorFrames(self.sources, tuple(self.episodes[int(i)] for i in episodes))


def sensed_from(
    dataset,
    sensors,
    *,
    allowed_fused_views: set[str] | frozenset[str] | None = None,
    allow_record_views: bool = False,
):
    groups = tuple(group for group in sensors.sensor_groups() if group != "camera")
    if not groups:
        return None
    sources = {group: tuple(entry.source for entry in sensors.inputs(group)) for group in groups}
    expected_shapes = {}
    expected_fused_views: dict[str, tuple[str, ...]] = {}
    for row in dataset.rows:
        for group, inputs in sources.items():
            for source in inputs:
                key = f"{group}:{source}"
                if key not in row.sensed:
                    raise ValueError(f"episode {row.index} lacks required sensed input {key!r}")
                series = row.sensed[key]
                if len(series) != row.length:
                    raise ValueError(f"{key}: sensor and episode lengths disagree")
                if series.values.shape[-1] != sensors.channels(group):
                    raise ValueError(f"{key}: channel count differs from model")
                if not np.all(series.timing[:, 3] == 1):
                    raise ValueError(f"{key}: required sensor contains unavailable samples")
                shape = series.values.shape[1:]
                if group in expected_shapes and shape != expected_shapes[group]:
                    raise ValueError(f"{group}: sensor shapes differ within the dataset")
                expected_shapes[group] = shape

                # Validate source-view provenance for fused 3D representations to prevent record-view leakage
                if group in ("pointcloud_fused", "voxels"):
                    spec = getattr(series, "spec", None) or {}
                    views = spec.get("views")
                    if views is not None:
                        v_tuple = tuple(str(v) for v in views)
                        if not allow_record_views:
                            bad = [v for v in v_tuple if v.lower() in FORBIDDEN_POLICY_FUSED_VIEWS]
                            if bad:
                                raise ValueError(
                                    f"episode {row.index} {key!r} fuses forbidden record/visualization view(s) {bad} "
                                    f"(views={list(v_tuple)}); re-fuse from policy-observed views only"
                                )
                        if allowed_fused_views is not None:
                            extra = [v for v in v_tuple if v not in allowed_fused_views]
                            if extra:
                                raise ValueError(
                                    f"episode {row.index} {key!r} includes view(s) {extra} outside allowed {sorted(allowed_fused_views)}"
                                )
                        if key in expected_fused_views and v_tuple != expected_fused_views[key]:
                            raise ValueError(
                                f"{key}: fused source views differ across episodes "
                                f"({list(expected_fused_views[key])} vs {list(v_tuple)})"
                            )
                        expected_fused_views[key] = v_tuple
    return SensorFrames(sources, tuple(dict(row.sensed) for row in dataset.rows))
