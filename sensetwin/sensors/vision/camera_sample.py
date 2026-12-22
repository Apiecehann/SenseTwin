"""Acquisition-time camera snapshots; clocks and poses belong to frames."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sensetwin.sensors.geometry.pointcloud import (
    depth_to_pointcloud,
    pointcloud_input,
)
from sensetwin.sensors.vision.camera import _resolve_env_ids
from sensetwin.sensors.vision.camera_sample_state import (
    _CACHE,
    numpy_value,
    sample_state,
)
from sensetwin.sensors.vision.lens import LensModel
from sensetwin.sensors.vision.rays import ray_grid


@dataclass(frozen=True)
class CameraSample:
    rgb: np.ndarray
    depth: np.ndarray | None
    pose: np.ndarray
    timing: np.ndarray  # acquisition, available, decision, valid; (E, 4)
    lens: LensModel

    def values(
        self,
        modality: str,
        *,
        env_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        selected = _resolve_env_ids(env_ids, int(self.rgb.shape[0]))
        if modality == "rgb":
            return self.rgb[selected].copy()
        if self.depth is None:
            raise ValueError(
                f"required {modality} input has no depth measurement"
            )
        depth = self.depth[selected]
        return _depth_values(depth, self.lens, modality)


def _depth_values(
    depth: np.ndarray,
    lens: LensModel,
    modality: str,
) -> np.ndarray:
    if modality == "depth":
        valid = _depth_mask(depth, lens)
        return np.stack(
            (np.where(valid, depth, 0), valid),
            axis=-1,
        ).astype(np.float32)
    if modality == "pointcloud":
        points, valid = depth_to_pointcloud(depth, lens)
        return pointcloud_input(points, valid)
    raise ValueError(f"unsupported camera modality {modality!r}")


def _depth_mask(depth: np.ndarray, lens: LensModel) -> np.ndarray:
    values = np.asarray(depth)
    expected = (lens.height, lens.width)
    if values.ndim < 2 or values.shape[-2:] != expected:
        raise ValueError(
            f"depth shape {values.shape} disagrees with lens "
            f"{lens.height}x{lens.width}"
        )
    return (
        np.isfinite(values)
        & (values > 0)
        & ray_grid(lens).inside
    )


def sample_camera(
    sensor: Any,
    lens: LensModel,
    decision_time: float,
    *,
    allow_bvh_depth: bool = True,
    step_id: int | None = None,
    depth_profile: str = "",
    view_name: str = "",
) -> CameraSample:
    """Return causal, owned samples without relabelling a reused frame.

    When a photorealistic USD renderer produces RGB without native depth,
    cast calibrated metric ray-distance depth through the scene BVH when
    allowed, preserving pixel-exact RGB-D alignment.
    """
    rgb, depth, pose, timing = sample_state(
        sensor,
        lens,
        decision_time,
        allow_bvh_depth=allow_bvh_depth,
        step_id=step_id,
        depth_profile=depth_profile,
        view_name=view_name,
    )
    return CameraSample(rgb, depth, pose, timing, lens)


def reset_camera_sample(sensor: Any, env_ids: Any = None) -> None:
    cache = getattr(sensor, _CACHE, None)
    if cache is None:
        return
    if env_ids is None:
        delattr(sensor, _CACHE)
    else:
        ids = numpy_value(env_ids).astype(int).reshape(-1)
        cache["frames"][ids] = -1
