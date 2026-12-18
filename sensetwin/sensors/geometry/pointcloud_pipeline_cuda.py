"""Device-resident voxel mean and FPS hand-off for selected point clouds."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from sensetwin.sensors.geometry.fps_cuda_graph import run_fps
from sensetwin.sensors.geometry.pointcloud_voxel import validate_leaf

BATCH_LIMIT = 64


@dataclass(frozen=True)
class DeviceCloud:
    """Selected world points and metadata that remain on the GPU."""

    xyz: object
    rgb: object
    source_ids: object
    source_names: tuple[str, ...]


@dataclass(frozen=True)
class DeviceVoxelMean:
    """Device voxel means and internal per-cell counts."""

    xyz: object
    rgb: object
    source_ids: object
    counts: object


@lru_cache(maxsize=16)
def _voxel_params(bounds: tuple, leaf: float, device: str) -> tuple:
    import torch

    low = np.asarray(bounds[0], dtype=np.float32)
    high = np.asarray(bounds[1], dtype=np.float32)
    inverse = np.float32(1.0) / np.float32(leaf)
    origin = np.floor(low * inverse).astype(np.int64)
    spans = np.floor(high * inverse).astype(np.int64) - origin + 1
    return (
        torch.tensor(origin, dtype=torch.int64, device=device),
        torch.tensor(spans, dtype=torch.int64, device=device),
        torch.tensor(inverse, dtype=torch.float32, device=device),
        torch.tensor(
            8 * np.finfo(np.float32).eps, dtype=torch.float32, device=device,
        ),
    )


def voxel_mean_device(
    cloud: DeviceCloud, bounds: tuple, leaf: float,
) -> DeviceVoxelMean:
    """Apply the CPU reference cell partition and rounding on CUDA tensors."""
    leaf = validate_leaf(leaf)
    if cloud.xyz.shape[0] == 0:
        return _empty_mean(cloud)
    origin, spans, inverse, epsilon = _voxel_params(
        bounds, float(leaf), str(cloud.xyz.device),
    )
    import torch

    keys, order = _device_keys(cloud.xyz, origin, spans, inverse, epsilon)
    starts = _group_starts(keys[order])
    counts = _counts(starts, keys.shape[0])
    sums = _sum_by_group(cloud.xyz.float(), order, counts)
    colors = _sum_by_group(cloud.rgb.float(), order, counts)
    xyz = (sums / counts[:, None]).to(torch.float32)
    mean_color = colors / counts[:, None]
    rgb = torch.clamp(torch.round(mean_color), 0, 255).to(torch.uint8)
    return DeviceVoxelMean(
        xyz, rgb, cloud.source_ids[order[starts]], counts.to(torch.uint32),
    )


def _empty_mean(cloud: DeviceCloud) -> DeviceVoxelMean:
    return DeviceVoxelMean(
        cloud.xyz, cloud.rgb, cloud.source_ids, _point_counts(cloud.xyz),
    )


def _point_counts(xyz: object) -> object:
    import torch

    return torch.ones(
        xyz.shape[0], dtype=torch.uint32, device=xyz.device,
    )


def _device_keys(xyz: object, origin: object, spans: object,
                 inverse: object, epsilon: object) -> tuple:
    import torch

    scaled = xyz * inverse
    nearest = torch.round(scaled)
    tolerance = epsilon * torch.maximum(
        torch.ones_like(scaled), torch.abs(scaled),
    )
    stable = torch.where(
        torch.abs(scaled - nearest) <= tolerance, nearest, scaled,
    )
    shifted = torch.floor(stable).to(torch.int64) - origin
    keys = shifted[:, 0] + spans[0] * (
        shifted[:, 1] + spans[1] * shifted[:, 2]
    )
    return keys, torch.argsort(keys, stable=True)


def _group_starts(sorted_keys: object) -> object:
    import torch

    changes = torch.ones_like(sorted_keys, dtype=torch.bool)
    changes[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return torch.nonzero(changes, as_tuple=False).flatten()


def _counts(starts: object, size: int) -> object:
    import torch

    ends = torch.cat((starts[1:], starts.new_tensor([size])))
    return ends - starts


def _sum_by_group(values: object, order: object, counts: object) -> object:
    import torch

    return torch.segment_reduce(
        values[order], "sum", lengths=counts,
    )


def sample_device_clouds(
    clouds: tuple[DeviceCloud, ...], num_points: int, *, seed: int,
    use_fps: bool,
) -> tuple[DeviceCloud, ...]:
    """Sample device clouds without returning voxel results to the host."""
    if not use_fps:
        return _random_sample(clouds, num_points, seed)
    output = []
    for start in range(0, len(clouds), BATCH_LIMIT):
        chunk = clouds[start:start + BATCH_LIMIT]
        indices = _fps_batch(chunk, num_points, seed)
        output.extend(_gather_sampled(chunk, indices))
    return tuple(output)


def _gather_sampled(
    clouds: tuple[DeviceCloud, ...], indices: tuple[object, ...],
) -> list[DeviceCloud]:
    return [_gather_cloud(cloud, selected)
            for cloud, selected in zip(clouds, indices, strict=True)]


def _random_sample(
    clouds: tuple[DeviceCloud, ...], count: int, seed: int,
) -> tuple[DeviceCloud, ...]:
    output = []
    for cloud in clouds:
        selected = _random_indices(cloud.xyz.shape[0], count, seed,
                                   cloud.xyz.device)
        output.append(_gather_cloud(cloud, selected))
    return tuple(output)


def _gather_cloud(cloud: DeviceCloud, selected: object) -> DeviceCloud:
    return DeviceCloud(
        cloud.xyz[selected], cloud.rgb[selected],
        cloud.source_ids[selected], cloud.source_names,
    )


def _fps_batch(
    clouds: tuple[DeviceCloud, ...], count: int, seed: int,
) -> tuple[object, ...]:
    prepared = [_prepare_fps(cloud.xyz, count, seed) for cloud in clouds]
    eligible = [index for index, (points, _) in enumerate(prepared)
                if points.shape[0] > count]
    sampled = _run_fps(prepared, eligible, count)
    return _restore_fps(clouds, prepared, sampled, count, seed)


def _prepare_fps(xyz: object, count: int, seed: int) -> tuple:
    if xyz.shape[0] == 0:
        return xyz, None
    if xyz.shape[0] <= count:
        return xyz, None
    return _prepool_fps(xyz, count, seed)


def _prepool_fps(xyz: object, count: int, seed: int) -> tuple:
    limit = max(24000, count * 8)
    if xyz.shape[0] <= limit:
        return xyz, None
    import torch

    rng = np.random.default_rng(seed)
    selected = rng.choice(xyz.shape[0], size=limit, replace=False)
    mapping = torch.as_tensor(selected, dtype=torch.int64, device=xyz.device)
    return xyz[mapping], mapping


def _run_fps(prepared: list, eligible: list[int], count: int) -> dict:
    if not eligible:
        return {}
    try:
        points, valid = _fps_padded_batch(prepared, eligible)
    except Exception as error:
        raise RuntimeError(
            f"FPS CUDA graph: padded input preparation failed: {error}"
        ) from error
    selected = run_fps(points, valid, count)
    return dict(zip(eligible, selected, strict=True))


def _fps_padded_batch(prepared: list, eligible: list[int]) -> tuple:
    import torch

    maximum = max(prepared[index][0].shape[0] for index in eligible)
    first = prepared[eligible[0]][0]
    points = first.new_zeros((len(eligible), maximum, 3))
    valid = torch.zeros(
        (len(eligible), maximum), dtype=torch.bool, device=first.device,
    )
    for row, index in enumerate(eligible):
        cloud = prepared[index][0]
        points[row, :cloud.shape[0]] = cloud
        valid[row, :cloud.shape[0]] = True
    return points, valid


def _restore_fps(
    clouds: tuple[DeviceCloud, ...], prepared: list, sampled: dict,
    count: int, seed: int,
) -> tuple[object, ...]:
    import torch

    output = []
    for index, cloud in enumerate(clouds):
        size = cloud.xyz.shape[0]
        selected = _fps_choice(sampled, prepared, index, size, count, seed,
                               cloud.xyz.device)
        output.append(selected)
    return tuple(output)


def _fps_choice(
    sampled: dict, prepared: list, index: int, size: int,
    count: int, seed: int, device: object,
) -> object:
    import torch

    if size == 0:
        return torch.zeros((0,), dtype=torch.int64, device=device)
    if index in sampled:
        return _sampled_fps_choice(sampled[index], prepared[index][1])
    return _padded_indices(size, count, seed, device)


def _sampled_fps_choice(selected: object, mapping: object) -> object:
    return selected if mapping is None else mapping[selected]


def _random_indices(size: int, count: int, seed: int, device: object) -> object:
    import torch

    rng = np.random.default_rng(seed)
    replace = size < count
    indices = rng.choice(size, size=count, replace=replace)
    return torch.as_tensor(indices, dtype=torch.int64, device=device)


def _padded_indices(size: int, count: int, seed: int, device: object) -> object:
    import torch

    rng = np.random.default_rng(seed)
    padding = rng.choice(size, size=count - size, replace=True)
    indices = np.concatenate((np.arange(size), padding))
    return torch.as_tensor(indices, dtype=torch.int64, device=device)


def host_cloud(cloud: DeviceCloud) -> tuple:
    """Copy only the final required public arrays to host."""
    return (
        cloud.xyz.cpu().numpy(), cloud.rgb.cpu().numpy(),
        cloud.source_ids.cpu().numpy(),
    )
