"""Ordered, bounded per-environment 3D capture."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
from typing import Any

import numpy as np

from sensetwin.envs.sensed import capture_multiview_3d
from sensetwin.sensors.geometry.geometry_3d import (
    CameraViewSample,
    DEFAULT_WORKSPACE_BOUNDS,
    FusedPointCloud,
    VoxelGrid3D,
    farthest_point_sample,
    voxelize_pointcloud,
)

DEFAULT_WORKERS = 4


@dataclass(frozen=True)
class PointCloudCapture:
    """One environment's optional dense and model-ready 3D outputs."""

    env_index: int
    points: np.ndarray | None
    voxel: VoxelGrid3D | None = None
    voxel_volume: np.ndarray | None = None
    views: tuple[CameraViewSample, ...] = ()
    dense: FusedPointCloud | None = None


def capture_pointclouds(
    env: Any,
    env_indices: Sequence[int],
    *,
    sensed: dict[str, dict],
    num_points: int | None,
    voxel_size_m: float | None = None,
    bounds: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
    ] = DEFAULT_WORKSPACE_BOUNDS,
    voxel_leaf_m: float = 0.005,
    retain_dense: Iterable[int] = (),
    max_workers: int | None = None,
) -> tuple[PointCloudCapture, ...]:
    """Captures environments concurrently and returns them in input order."""
    indices = _unique_indices(env_indices)
    workers = _worker_count(max_workers, len(indices))
    retained = frozenset(int(env) for env in retain_dense)

    def work(env_index: int) -> PointCloudCapture:
        return _capture_one(
            env,
            env_index,
            sensed=sensed,
            num_points=num_points,
            voxel_size_m=voxel_size_m,
            bounds=bounds,
            voxel_leaf_m=voxel_leaf_m,
            retain_dense=env_index in retained,
        )

    return tuple(_ordered_map(indices, work, workers))


def _capture_one(
    env: Any,
    env_index: int,
    *,
    sensed: dict[str, dict],
    num_points: int | None,
    voxel_size_m: float | None,
    bounds: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
    ],
    voxel_leaf_m: float,
    retain_dense: bool,
) -> PointCloudCapture:
    views, dense, _ = capture_multiview_3d(
        env,
        env_index=env_index,
        sensed=sensed,
        bounds=bounds,
        voxel_leaf_m=voxel_leaf_m,
        compute_voxels=False,
    )
    points = _sample_points(dense, num_points)
    voxel, volume = _voxel_volume(dense, voxel_size_m, bounds)
    return PointCloudCapture(
        env_index=env_index,
        points=points,
        voxel=voxel if retain_dense else None,
        voxel_volume=volume,
        views=tuple(views) if retain_dense else (),
        dense=dense if retain_dense else None,
    )


def _sample_points(
    dense: FusedPointCloud,
    num_points: int | None,
) -> np.ndarray | None:
    if num_points is None:
        return None
    count = int(num_points)
    if count < 1:
        raise ValueError("num_points must be positive or None")
    if dense.num_points == 0:
        return np.zeros((count, 6), dtype=np.float32)
    selected = farthest_point_sample(dense.xyz, count, seed=0)
    return np.concatenate(
        [
            dense.xyz[selected].astype(np.float32),
            dense.rgb[selected].astype(np.float32) / 255.0,
        ],
        axis=-1,
    )


def _voxel_volume(
    dense: FusedPointCloud,
    voxel_size_m: float | None,
    bounds: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
    ],
) -> tuple[VoxelGrid3D | None, np.ndarray | None]:
    if voxel_size_m is None:
        return None, None
    grid = voxelize_pointcloud(
        dense,
        voxel_size_m=float(voxel_size_m),
        bounds=bounds,
    )
    return grid, grid.to_dense(include_rgb=True)


def _ordered_map(
    items: Sequence[int],
    function: Callable[[int], PointCloudCapture],
    workers: int,
) -> list[PointCloudCapture]:
    if workers == 1:
        return [function(item) for item in items]
    pending: deque[Future[PointCloudCapture]] = deque()
    results: list[PointCloudCapture] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for item in items:
            pending.append(executor.submit(function, item))
            if len(pending) >= workers * 2:
                results.append(pending.popleft().result())
        while pending:
            results.append(pending.popleft().result())
    return results


def _unique_indices(env_indices: Sequence[int]) -> tuple[int, ...]:
    indices = tuple(int(env) for env in env_indices)
    if len(set(indices)) != len(indices):
        raise ValueError("env_indices must not contain duplicates")
    invalid = [env for env in indices if env < 0]
    if invalid:
        raise ValueError(f"env_indices {invalid} must be nonnegative")
    return indices


def _worker_count(requested: int | None, count: int) -> int:
    if count == 0:
        return 1
    if requested is None:
        return min(DEFAULT_WORKERS, count, os.cpu_count() or 1)
    if int(requested) < 1:
        raise ValueError("max_workers must be positive")
    return min(int(requested), count)
