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
    voxelize_pointcloud,
)
from sensetwin.sensors.geometry.pointcloud_batch import (
    fuse_pointcloud_batch,
)
from sensetwin.envs.pointcloud_capture_batch import (
    as_fused_clouds,
    capture_point_arrays,
    sample_captured_clouds,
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
    retain_dense: bool = False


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
    backend: str = "cuda",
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
                voxel_leaf_m=voxel_leaf_m,
                backend=backend,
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
        fuse=False,
    )
    return PointCloudCapture(
        env_index=env_index,
        points=None,
        views=tuple(views),
        dense=dense,
        retain_dense=retain_dense,
    )


def _finish_batch(
    captures: Sequence[PointCloudCapture],
    num_points: int | None,
    voxel_size_m: float | None,
    bounds: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
    ],
    voxel_leaf_m: float,
    backend: str = "cuda",
) -> list[PointCloudCapture]:
    dense_clouds, sampled = _fuse_batch(
        captures, bounds, voxel_leaf_m, num_points, voxel_size_m, backend,
    )
    if sampled is None:
        sampled = sample_captured_clouds(dense_clouds, num_points, backend)
    samples = capture_point_arrays(sampled, num_points)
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
                views=_retained_views(item),
                dense=_retained_dense(item, dense),
            )
        )
    return output


def _retained_voxel(item, voxel, voxel_size_m):
    if item.retain_dense and voxel_size_m is not None:
        return voxel
    return None


def _retained_views(item: PointCloudCapture) -> tuple[CameraViewSample, ...]:
    return item.views if item.retain_dense else ()


def _retained_dense(
    item: PointCloudCapture, cloud: FusedPointCloud,
) -> FusedPointCloud | None:
    return cloud if item.retain_dense else None


def _fuse_batch(
    captures: Sequence[PointCloudCapture], bounds: tuple, leaf: float,
    num_points: int | None, voxel_size_m: float | None, backend: str,
) -> tuple[list[FusedPointCloud], tuple[FusedPointCloud, ...] | None]:
    retained = _prefused_clouds(captures)
    if retained is not None:
        return retained, None
    need_dense = _needs_dense(captures, voxel_size_m)
    result = fuse_pointcloud_batch(
        [item.views for item in captures],
        bounds=bounds,
        voxel_leaf_m=leaf,
        num_points=num_points,
        use_fps=True,
        seed=0,
        backend=backend,
        include_dense=need_dense,
    )
    dense = result.dense or result.clouds
    return as_fused_clouds(dense, bounds), tuple(as_fused_clouds(
        result.clouds, bounds,
    ))


def _prefused_clouds(captures: Sequence[PointCloudCapture]):
    retained = [item.dense for item in captures]
    if all(cloud is not None for cloud in retained):
        return retained
    if any(cloud is not None for cloud in retained):
        raise RuntimeError("capture mixed pre-fused and deferred clouds")
    return None


def _needs_dense(captures, voxel_size_m) -> bool:
    return voxel_size_m is not None or any(
        item.retain_dense for item in captures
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
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return _submit_bounded(executor, items, function, workers)


def _submit_bounded(
    executor: ThreadPoolExecutor, items: Sequence[int],
    function: Callable[[int], PointCloudCapture], workers: int,
) -> list[PointCloudCapture]:
    pending: deque[Future[PointCloudCapture]] = deque()
    results: list[PointCloudCapture] = []
    for item in items:
        pending.append(executor.submit(function, item))
        if len(pending) >= workers * 2:
            results.append(pending.popleft().result())
    _drain(pending, results)
    return results


def _drain(
    pending: deque[Future[PointCloudCapture]],
    results: list[PointCloudCapture],
) -> None:
    while pending:
        results.append(pending.popleft().result())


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
    return _requested_workers(requested, count)


def _requested_workers(requested: int, count: int) -> int:
    if int(requested) < 1:
        raise ValueError("max_workers must be positive")
    return min(int(requested), count)
