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
from sensetwin.sensors.geometry.fps_batch import (
    farthest_point_sample_batch,
)

DEFAULT_WORKERS = 4
DEFAULT_BATCH = 64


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

    captures: list[PointCloudCapture] = []
    for start in range(0, len(indices), DEFAULT_BATCH):
        batch = indices[start : start + DEFAULT_BATCH]
        fused = _ordered_map(batch, work, workers)
        captures.extend(
            _finish_batch(
                fused,
                num_points=num_points,
                voxel_size_m=voxel_size_m,
                bounds=bounds,
            )
        )
    return tuple(captures)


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
    return PointCloudCapture(
        env_index=env_index,
        points=None,
        views=tuple(views) if retain_dense else (),
        dense=dense,
    )


def _finish_batch(
    captures: Sequence[PointCloudCapture],
    num_points: int | None,
    voxel_size_m: float | None,
    bounds: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
    ],
) -> list[PointCloudCapture]:
    dense_clouds = [_dense_of(item) for item in captures]
    samples = _sample_points(
        dense_clouds,
        num_points,
    )
    output = []
    for item, dense, points in zip(
        captures,
        dense_clouds,
        samples,
        strict=True,
    ):
        voxel, volume = _voxel_volume(
            dense,
            voxel_size_m,
            bounds,
        )
        output.append(
            PointCloudCapture(
                env_index=item.env_index,
                points=points,
                voxel=_retained_voxel(item, voxel, voxel_size_m),
                voxel_volume=volume,
                views=item.views,
                dense=item.dense if item.views else None,
            )
        )
    return output


def _retained_voxel(item, voxel, voxel_size_m):
    if item.views and voxel_size_m is not None:
        return voxel
    return None


def _dense_of(capture: PointCloudCapture) -> FusedPointCloud:
    if capture.dense is None:
        raise RuntimeError("fusion did not retain its dense cloud")
    return capture.dense


def _sample_points(
    dense_clouds: Sequence[FusedPointCloud],
    num_points: int | None,
) -> tuple[np.ndarray | None, ...]:
    if num_points is None:
        return tuple(None for _ in dense_clouds)
    count = int(num_points)
    if count < 1:
        raise ValueError("num_points must be positive or None")
    nonempty = [
        index
        for index, dense in enumerate(dense_clouds)
        if dense.num_points > 0
    ]
    sampled = farthest_point_sample_batch(
        [dense_clouds[index].xyz for index in nonempty],
        count,
        seed=0,
    )
    by_index = dict(zip(nonempty, sampled, strict=True))
    output: list[np.ndarray] = []
    for index, dense in enumerate(dense_clouds):
        if dense.num_points == 0:
            output.append(
                np.zeros((count, 6), dtype=np.float32)
            )
            continue
        selected = by_index[index]
        output.append(
            np.concatenate(
                [
                    dense.xyz[selected].astype(np.float32),
                    dense.rgb[selected].astype(np.float32) / 255.0,
                ],
                axis=-1,
            )
        )
    return tuple(output)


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
