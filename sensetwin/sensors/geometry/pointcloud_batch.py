"""Batched depth unprojection with an explicit CPU reference backend."""
from __future__ import annotations

from itertools import chain
from typing import Any, Literal

import numpy as np

from sensetwin.sensors.geometry.pointcloud import depth_to_pointcloud
from sensetwin.sensors.geometry.pointcloud_batch_cuda import (
    DenseCloudData,
    fuse_cuda_depth_views,
)

_BOUNDS = tuple[tuple[float, float, float], tuple[float, float, float]]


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
