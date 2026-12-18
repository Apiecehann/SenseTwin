"""Batched depth unprojection with an explicit CPU reference backend."""
from __future__ import annotations

from itertools import chain
from typing import Any, Literal

import numpy as np

from sensetwin.sensors.geometry.pointcloud import depth_to_pointcloud
from sensetwin.sensors.geometry.pointcloud_batch_cuda import (
    DenseCloudData,
    fuse_cuda_depth_views_device,
    fuse_cuda_depth_views,
)
from sensetwin.sensors.geometry.pointcloud_pipeline_cuda import (
    DeviceCloud,
    host_cloud,
    sample_device_clouds,
    voxel_mean_device,
)
from sensetwin.sensors.geometry.pointcloud_voxel import voxel_mean
from sensetwin.sensors.geometry.fps_batch import farthest_point_sample_batch

_BOUNDS = tuple[tuple[float, float, float], tuple[float, float, float]]


class CloudBatchResult:
    """Final public clouds plus optional unsampled diagnostic clouds."""

    def __init__(
        self, clouds: tuple[DenseCloudData, ...],
        dense: tuple[DenseCloudData, ...] | None,
    ) -> None:
        self.clouds = clouds
        self.dense = dense


def fuse_depth_views_batch(
    groups: tuple[tuple[CameraViewSample, ...], ...],
    *,
    bounds: _BOUNDS,
    backend: Literal["cuda", "reference"] = "cuda",
) -> tuple[DenseCloudData, ...]:
    """Fuse environment-ordered view groups, restoring their public order."""
    _validate_backend(backend)
    groups = _validated_groups(groups)
    if backend == "reference":
        return tuple(_reference_group(group, bounds) for group in groups)
    torch = _require_cuda()
    views = tuple(chain.from_iterable(groups))
    if not views:
        return ()
    return fuse_cuda_depth_views(views, groups, bounds=bounds, torch=torch)


def fuse_pointcloud_batch(
    groups: tuple[tuple[CameraViewSample, ...], ...],
    *,
    bounds: _BOUNDS,
    voxel_leaf_m: float,
    num_points: int | None = None,
    use_fps: bool = False,
    seed: int = 0,
    backend: Literal["cuda", "reference"] = "cuda",
    include_dense: bool = False,
) -> CloudBatchResult:
    """Fuse, voxel-reduce and sample without intermediate host copies."""
    _validate_backend(backend)
    groups = _validated_groups(groups)
    if backend == "reference":
        return _reference_pipeline(
            groups, bounds, voxel_leaf_m, num_points, use_fps, seed,
            include_dense,
        )
    return _cuda_pipeline(
        groups, bounds, voxel_leaf_m, num_points, use_fps, seed,
        include_dense,
    )


def _reference_pipeline(
    groups: tuple, bounds: _BOUNDS, leaf: float,
    num_points: int | None, use_fps: bool, seed: int, include_dense: bool,
) -> CloudBatchResult:
    fused = fuse_depth_views_batch(groups, bounds=bounds, backend="reference")
    dense = tuple(_host_voxel(item, leaf) for item in fused)
    clouds = tuple(
        _host_sample(item, num_points, use_fps, seed) for item in dense
    )
    return CloudBatchResult(clouds, dense if include_dense else None)


def _host_voxel(item: DenseCloudData, leaf: float) -> DenseCloudData:
    if leaf <= 0.0:
        return item
    means = voxel_mean(item.xyz, item.rgb, item.source_ids, leaf)
    return DenseCloudData(
        means.xyz, means.rgb, means.source_ids, item.source_names,
    )


def _host_sample(
    item: DenseCloudData, num_points: int | None, use_fps: bool, seed: int,
) -> DenseCloudData:
    if num_points is None or num_points <= 0 or item.xyz.shape[0] == 0:
        return item
    if use_fps:
        selected = farthest_point_sample_batch(
            (item.xyz,), int(num_points), seed=seed, backend="reference",
        )[0]
    else:
        selected = _random_host_indices(item.xyz.shape[0], num_points, seed)
    return DenseCloudData(
        item.xyz[selected], item.rgb[selected], item.source_ids[selected],
        item.source_names,
    )


def _random_host_indices(size: int, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(size, size=int(count), replace=size < count)


def _cuda_pipeline(
    groups: tuple, bounds: _BOUNDS, leaf: float,
    num_points: int | None, use_fps: bool, seed: int, include_dense: bool,
) -> CloudBatchResult:
    torch = _require_cuda()
    views = tuple(chain.from_iterable(groups))
    if not views:
        return CloudBatchResult((), () if include_dense else None)
    fused = fuse_cuda_depth_views_device(
        views, groups, bounds=bounds, torch=torch,
    )
    return _process_device(
        fused, bounds, leaf, num_points, use_fps, seed, include_dense,
    )


def _process_device(
    fused: tuple[DeviceCloud, ...], bounds: _BOUNDS, leaf: float,
    num_points: int | None, use_fps: bool, seed: int, include_dense: bool,
) -> CloudBatchResult:
    try:
        dense = tuple(_device_voxel(item, bounds, leaf) for item in fused)
        host_dense = _optional_host_dense(dense, include_dense)
        clouds = _device_sample(
            dense, num_points, use_fps, seed, host_dense,
        )
        return CloudBatchResult(clouds, host_dense)
    except ValueError:
        raise
    except Exception as error:
        message = (
            f"point-cloud CUDA backend: voxel/sampling failed: {error}"
        )
        raise RuntimeError(message) from error


def _device_voxel(
    item: DeviceCloud, bounds: _BOUNDS, leaf: float,
) -> DeviceCloud:
    if leaf <= 0.0:
        return item
    means = voxel_mean_device(item, bounds, leaf)
    return DeviceCloud(
        means.xyz, means.rgb, means.source_ids, item.source_names,
    )


def _optional_host_dense(
    dense: tuple[DeviceCloud, ...], include_dense: bool,
) -> tuple[DenseCloudData, ...] | None:
    if not include_dense:
        return None
    return tuple(_device_host(item) for item in dense)


def _device_host(item: DeviceCloud) -> DenseCloudData:
    xyz, rgb, source = host_cloud(item)
    return DenseCloudData(xyz, rgb, source, item.source_names)


def _device_sample(
    dense: tuple[DeviceCloud, ...], num_points: int | None,
    use_fps: bool, seed: int,
    host_dense: tuple[DenseCloudData, ...] | None,
) -> tuple[DenseCloudData, ...]:
    if num_points is None or num_points <= 0:
        return host_dense or tuple(_device_host(item) for item in dense)
    sampled = sample_device_clouds(
        dense, int(num_points), seed=seed, use_fps=use_fps,
    )
    return tuple(_device_host(item) for item in sampled)


def _validated_groups(groups: tuple) -> tuple:
    for group in groups:
        _validate_group(group)
        for view in group:
            _validate_static_view(view)
    return groups


def _validate_backend(backend: str) -> None:
    if backend not in {"cuda", "reference"}:
        raise ValueError("backend must be 'cuda' or 'reference'")


def _validate_group(group: tuple[CameraViewSample, ...]) -> None:
    if len(group) > 256:
        raise ValueError("a fused cloud supports at most 256 source views")


def _validate_static_view(view: CameraViewSample) -> None:
    if view.depth_kind not in ("ray_distance", "z"):
        raise ValueError(f"unknown depth convention {view.depth_kind!r}")
    limit = view.max_range
    if limit is not None and (not np.isfinite(limit) or limit <= 0):
        raise ValueError(
            "max_range must be a positive finite distance in metres"
        )


def _reference_group(
    group: tuple[CameraViewSample, ...], bounds: _BOUNDS,
) -> DenseCloudData:
    low = np.asarray(bounds[0], dtype=np.float32)
    high = np.asarray(bounds[1], dtype=np.float32)
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for index, view in enumerate(group):
        points, valid = depth_to_pointcloud(
            view.depth, view.lens, depth_kind=view.depth_kind,
            camera_to_world=view.pose_w, max_range=view.max_range,
        )
        xyz = points[valid]
        rgb = np.asarray(view.rgb, dtype=np.uint8)[valid]
        inside = np.all((xyz >= low) & (xyz <= high), axis=-1)
        chunks.append((
            xyz[inside], rgb[inside],
            np.full(int(inside.sum()), index, dtype=np.uint8),
        ))
    if not chunks:
        return DenseCloudData(
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            tuple(view.name for view in group),
        )
    xyz, rgb, source = (np.concatenate(parts) for parts in zip(*chunks))
    return DenseCloudData(
        xyz.astype(np.float32), rgb, source,
        tuple(view.name for view in group),
    )


def _require_cuda() -> Any:
    torch = _import_torch()
    if not _cuda_available(torch):
        raise RuntimeError(
            "point-cloud CUDA backend: CUDA is unavailable; "
            "pass backend='reference' for CPU fusion"
        )
    return torch


def _import_torch() -> Any:
    try:
        import torch
    except Exception as error:
        message = f"point-cloud CUDA backend: torch import failed: {error}"
        raise RuntimeError(message) from error
    return torch


def _cuda_available(torch: Any) -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception as error:
        message = f"point-cloud CUDA backend: CUDA probe failed: {error}"
        raise RuntimeError(message) from error
