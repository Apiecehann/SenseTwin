"""CUDA kernels and bounded static-ray cache for batched point-cloud fusion."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import Any

import numpy as np

from sensetwin.sensors.vision.rays import ray_grid
from sensetwin.sensors.geometry.pointcloud_pipeline_cuda import DeviceCloud

_CACHE_SIZE = 8
_CUDA_LOCK = Lock()
_BOUNDS = tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class DenseCloudData:
    """Selected world points before CPU voxel and fixed-budget processing."""

    xyz: np.ndarray
    rgb: np.ndarray
    source_ids: np.ndarray
    source_names: tuple[str, ...]


@dataclass
class _DeviceBatch:
    """Device-resident static rays plus reusable dynamic input buffers."""

    origins: Any
    directions: Any
    inside: Any
    max_range: Any
    z_kind: Any
    low: Any
    high: Any
    depth: Any
    pose: Any
    rgb: Any
    present: Any


def fuse_cuda_depth_views(
    views: tuple[CameraViewSample, ...],
    groups: tuple[tuple[CameraViewSample, ...], ...],
    *,
    bounds: _BOUNDS,
    torch: Any,
) -> tuple[DenseCloudData, ...]:
    """Pack one dynamic patch, fuse once and restore environment order."""
    clouds = fuse_cuda_depth_views_device(
        views, groups, bounds=bounds, torch=torch,
    )
    return tuple(_host_group(cloud) for cloud in clouds)


def fuse_cuda_depth_views_device(
    views: tuple[CameraViewSample, ...],
    groups: tuple[tuple[CameraViewSample, ...], ...],
    *,
    bounds: _BOUNDS,
    torch: Any,
) -> tuple[DeviceCloud, ...]:
    """Fuse selected points while retaining their device tensors."""
    try:
        key = (
            tuple(_static_key(view) for view in views), _bounds_key(bounds),
            int(torch.cuda.current_device()),
        )
        with _CUDA_LOCK:
            batch = _cached_device_batch(key)
            _patch_dynamic(batch, views)
            points, mask = _unproject(batch)
            return _device_groups(batch, groups, points, mask)
    except ValueError:
        raise
    except Exception as error:
        message = f"point-cloud CUDA backend: GPU fusion failed: {error}"
        raise RuntimeError(message) from error


def _static_key(view: CameraViewSample) -> tuple:
    return (view.lens, view.depth_kind, view.max_range)


def _bounds_key(bounds: _BOUNDS) -> tuple:
    low = np.asarray(bounds[0], dtype=np.float32)
    high = np.asarray(bounds[1], dtype=np.float32)
    if low.shape != (3,) or high.shape != (3,):
        raise ValueError("workspace bounds must contain two XYZ triples")
    _validate_finite_bounds(low, high)
    _validate_bound_order(low, high)
    return tuple(low.tolist()), tuple(high.tolist())


def _validate_finite_bounds(low: np.ndarray, high: np.ndarray) -> None:
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("workspace bounds must be finite")


def _validate_bound_order(low: np.ndarray, high: np.ndarray) -> None:
    if np.any(low > high):
        raise ValueError("workspace lower bounds exceed upper bounds")


def _device_batch(key: tuple) -> _DeviceBatch:
    import torch

    static, bounds, _ = key
    grids = [ray_grid(entry[0]) for entry in static]
    height = max(grid.lens.height for grid in grids)
    width = max(grid.lens.width for grid in grids)
    shape = (len(grids), height, width)
    origins, directions, inside, present = _static_arrays(grids, shape)
    ranges = [np.inf if entry[2] is None else entry[2] for entry in static]
    return _DeviceBatch(
        origins=torch.from_numpy(origins).to("cuda"),
        directions=torch.from_numpy(directions).to("cuda"),
        inside=torch.from_numpy(inside).to("cuda"),
        max_range=torch.tensor(ranges, dtype=torch.float32, device="cuda"),
        z_kind=torch.tensor(
            [entry[1] == "z" for entry in static], device="cuda",
        ),
        low=torch.tensor(bounds[0], dtype=torch.float32, device="cuda"),
        high=torch.tensor(bounds[1], dtype=torch.float32, device="cuda"),
        depth=torch.zeros(shape, dtype=torch.float32, device="cuda"),
        pose=torch.zeros((len(grids), 7), dtype=torch.float32, device="cuda"),
        rgb=torch.zeros((*shape, 3), dtype=torch.uint8, device="cuda"),
        present=torch.from_numpy(present).to("cuda"),
    )


def _static_arrays(grids: list, shape: tuple[int, int, int]) -> tuple:
    origins = np.zeros((*shape, 3), dtype=np.float32)
    directions = np.zeros_like(origins)
    inside = np.zeros(shape, dtype=bool)
    present = np.zeros(shape, dtype=bool)
    sign = np.array([1.0, 1.0, -1.0])
    for index, grid in enumerate(grids):
        height, width = grid.shape
        region = (index, slice(0, height), slice(0, width))
        origins[region] = grid.origins * sign
        directions[region] = grid.directions * sign
        inside[region] = grid.inside
        present[region] = True
    return origins, directions, inside, present


@lru_cache(maxsize=_CACHE_SIZE)
def _cached_device_batch(key: tuple) -> _DeviceBatch:
    return _device_batch(key)


def _patch_dynamic(
    batch: _DeviceBatch, views: tuple[CameraViewSample, ...],
) -> None:
    import torch

    count, height, width = batch.depth.shape
    depth = np.zeros((count, height, width), dtype=np.float32)
    rgb = np.zeros((count, height, width, 3), dtype=np.uint8)
    pose = np.zeros((count, 7), dtype=np.float32)
    for index, view in enumerate(views):
        region = (index, slice(0, view.lens.height), slice(0, view.lens.width))
        depth[region] = _view_depth(view)
        rgb[region] = _view_rgb(view)
        pose[index] = _view_pose(view)
    batch.depth.copy_(torch.from_numpy(depth))
    batch.rgb.copy_(torch.from_numpy(rgb))
    batch.pose.copy_(torch.from_numpy(pose))


def _view_depth(view: CameraViewSample) -> np.ndarray:
    depth = np.asarray(view.depth)
    expected = (view.lens.height, view.lens.width)
    if depth.shape != expected:
        raise ValueError(
            f"depth shape {depth.shape} disagrees with lens "
            f"{view.lens.height}x{view.lens.width}"
        )
    return depth.astype(np.float32, copy=False)


def _view_rgb(view: CameraViewSample) -> np.ndarray:
    rgb = np.asarray(view.rgb)
    expected = (view.lens.height, view.lens.width, 3)
    if rgb.shape != expected:
        raise ValueError(
            f"RGB shape {rgb.shape} disagrees with lens {expected}"
        )
    return rgb.astype(np.uint8, copy=False)


def _view_pose(view: CameraViewSample) -> np.ndarray:
    pose = np.asarray(view.pose_w, dtype=np.float32)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("camera pose must be a finite XYZ xyzw vector")
    norm = np.linalg.norm(pose[3:])
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("camera quaternion must be unit length")
    return pose


def _host_group(cloud: DeviceCloud) -> DenseCloudData:
    return DenseCloudData(
        cloud.xyz.cpu().numpy(), cloud.rgb.cpu().numpy(),
        cloud.source_ids.cpu().numpy(), cloud.source_names,
    )


def _device_groups(
    batch: _DeviceBatch,
    groups: tuple[tuple[CameraViewSample, ...], ...],
    points: Any,
    mask: Any,
) -> tuple[DeviceCloud, ...]:
    import torch

    selected_xyz = points[mask]
    selected_rgb = batch.rgb[mask]
    selected_source = _selected_source(groups, mask, points.device)
    counts = mask.sum(dim=(1, 2)).cpu().tolist()
    outputs = []
    point_offset = 0
    for group in groups:
        point_count = sum(counts[:len(group)])
        counts = counts[len(group):]
        selected = slice(point_offset, point_offset + point_count)
        outputs.append(DeviceCloud(
            selected_xyz[selected], selected_rgb[selected],
            selected_source[selected], tuple(view.name for view in group),
        ))
        point_offset += point_count
    return tuple(outputs)


def _selected_source(groups: tuple, mask: Any, device: Any) -> Any:
    import torch

    local_ids = [index for group in groups for index in range(len(group))]
    view_ids = torch.tensor(local_ids, dtype=torch.uint8, device=device)
    source = view_ids[:, None, None].expand_as(mask)
    return source[mask]


def _unproject(batch: _DeviceBatch) -> tuple:
    import torch

    depth = batch.depth
    valid = torch.isfinite(depth) & (depth > 0) & batch.inside & batch.present
    valid &= depth <= batch.max_range[:, None, None]
    forward = -batch.directions[..., 2]
    valid &= (~batch.z_kind[:, None, None]) | (forward > 1e-8)
    distance = torch.where(valid, depth, torch.zeros_like(depth))
    axial = depth + batch.origins[..., 2]
    distance = torch.where(
        batch.z_kind[:, None, None],
        torch.where(forward > 1e-8, axial / forward.clamp_min(1e-8), 0.0),
        distance,
    )
    points = _world_points(batch, distance)
    in_box = torch.all((points >= batch.low) & (points <= batch.high), dim=-1)
    return points, valid & in_box


def _world_points(batch: _DeviceBatch, distance: Any) -> Any:
    import torch

    points = batch.origins + distance[..., None] * batch.directions
    norm = torch.linalg.vector_norm(batch.pose[:, 3:], dim=-1, keepdim=True)
    rotation = batch.pose[:, 3:] / norm
    vector = rotation[:, None, None, :3]
    scalar = rotation[:, None, None, 3:4]
    cross = 2 * torch.linalg.cross(vector.expand_as(points), points, dim=-1)
    rotated = (
        points + scalar * cross
        + torch.linalg.cross(vector, cross, dim=-1)
    )
    return rotated + batch.pose[:, None, None, :3]
