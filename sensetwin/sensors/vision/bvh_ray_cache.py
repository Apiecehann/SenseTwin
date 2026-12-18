"""Resident Device ray templates and GPU epilogue for pinhole BVH depth."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp


def ray_cache_key(
    lens: str,
    near_m: float,
    far_m: float,
    env_count: int,
    stage_id: int,
    visibility: tuple | None,
    device: str,
) -> tuple:
    """Identify every input that owns a resident ray-cache allocation."""
    return (
        lens, float(near_m), float(far_m), int(env_count),
        int(stage_id), visibility, str(device),
    )


def ray_stream(device: Any) -> Any | None:
    """Borrow the current Torch stream without taking stream ownership."""
    if wp.get_device(device).is_cpu:
        return None
    import torch

    torch_device = torch.device(str(device))
    return wp.stream_from_torch(torch.cuda.current_stream(torch_device))


def _scoped_stream(stream: Any | None) -> Any:
    if stream is None:
        return nullcontext()
    return wp.ScopedStream(stream, sync_enter=False)


def validate_ray_cache(
    cache: DeviceRayCache,
    env_count: int,
    pixel_count: int,
) -> None:
    """Reject incomplete or mismatched resident allocations before launch."""
    count = int(env_count) * int(pixel_count)
    expected = (
        ("origin_cam", pixel_count),
        ("direction_cam", pixel_count),
        ("cosine", pixel_count),
        ("near_ray", pixel_count),
        ("inside", pixel_count),
        ("world", count),
        ("origin_world", count),
        ("direction_world", count),
        ("distance", count),
    )
    for name, size in expected:
        _validate_cache_array(cache, name, int(size))
    _validate_cache_array(cache, "poses", int(env_count) * 7)
    _validate_cache_metadata(cache, env_count, pixel_count)


def _validate_cache_array(
    cache: DeviceRayCache, name: str, size: int,
) -> None:
    array = getattr(cache, name, None)
    if array is None or tuple(array.shape) != (size,):
        raise RuntimeError(f"Device ray cache has invalid {name}")


def _validate_cache_metadata(
    cache: DeviceRayCache, env_count: int, pixel_count: int,
) -> None:
    expected = (("env_count", env_count), ("pixels", pixel_count))
    for name, size in expected:
        if getattr(cache, name, None) != int(size):
            raise RuntimeError(f"Device ray cache {name} disagrees")


@dataclass
class DeviceRayCache:
    """Stable Device allocations for one lens, clip range and env layout."""

    key: tuple
    origin_cam: wp.array
    direction_cam: wp.array
    cosine: wp.array
    near_ray: wp.array
    inside: wp.array
    world: wp.array
    origin_world: wp.array
    direction_world: wp.array
    poses: wp.array
    distance: wp.array
    env_count: int
    pixels: int
    height: int
    width: int

    @classmethod
    def build(
        cls,
        *,
        key: tuple,
        origin_cam: np.ndarray,
        direction_cam: np.ndarray,
        inside: np.ndarray,
        near_m: float,
        env_count: int,
        height: int,
        width: int,
        device: str,
    ) -> DeviceRayCache:
        """Upload static templates once and allocate stable dynamic buffers."""
        direction_cam = np.asarray(direction_cam, dtype=np.float32)
        origin_cam = np.asarray(origin_cam, dtype=np.float32)
        pixels = int(origin_cam.shape[0])
        cosine = np.clip(-direction_cam[:, 2], 1e-4, 1.0)
        cosine = cosine.astype(np.float32)
        near_ray = (max(float(near_m), 0.0) / cosine).astype(np.float32)
        world = np.repeat(np.arange(env_count, dtype=np.int32), pixels)
        count = int(env_count) * pixels
        return cls(
            key=key,
            origin_cam=wp.array(origin_cam, dtype=wp.vec3, device=device),
            direction_cam=wp.array(direction_cam, dtype=wp.vec3, device=device),
            cosine=wp.array(cosine, dtype=wp.float32, device=device),
            near_ray=wp.array(near_ray, dtype=wp.float32, device=device),
            inside=wp.array(
                np.asarray(inside, dtype=bool).reshape(-1),
                dtype=wp.bool,
                device=device,
            ),
            world=wp.array(world, dtype=wp.int32, device=device),
            origin_world=wp.empty(count, dtype=wp.vec3, device=device),
            direction_world=wp.empty(count, dtype=wp.vec3, device=device),
            poses=wp.empty(env_count * 7, dtype=wp.float32, device=device),
            distance=wp.empty(count, dtype=wp.float32, device=device),
            env_count=int(env_count),
            pixels=pixels,
            height=int(height),
            width=int(width),
        )


@wp.kernel(enable_backward=False, module="unique")
def _generate_world_rays(
    poses: wp.array[wp.float32],
    origin_cam: wp.array[wp.vec3],
    direction_cam: wp.array[wp.vec3],
    near_ray: wp.array[wp.float32],
    origin_world: wp.array[wp.vec3],
    direction_world: wp.array[wp.vec3],
):
    ray_id = wp.tid()
    env = ray_id // origin_cam.shape[0]
    pixel = ray_id - env * origin_cam.shape[0]
    pose = env * 7
    x = poses[pose + 3]
    y = poses[pose + 4]
    z = poses[pose + 5]
    w = poses[pose + 6]
    rotation = wp.quat(x, y, z, w)
    norm = wp.sqrt(wp.dot(rotation, rotation))
    if norm > 1.0e-12:
        rotation = rotation / norm
    direction = wp.quat_rotate(rotation, direction_cam[pixel])
    origin = wp.quat_rotate(rotation, origin_cam[pixel])
    origin = origin + wp.vec3(
        poses[pose], poses[pose + 1], poses[pose + 2],
    )
    direction_world[ray_id] = direction
    origin_world[ray_id] = origin + direction * near_ray[pixel]


@wp.kernel(enable_backward=False, module="unique")
def _depth_epilogue(
    raw: wp.array[wp.float32],
    near_ray: wp.array[wp.float32],
    cosine: wp.array[wp.float32],
    inside: wp.array[wp.bool],
    far_m: wp.float32,
    depth: wp.array[wp.float32],
):
    ray_id = wp.tid()
    pixel = ray_id % near_ray.shape[0]
    hit = raw[ray_id]
    valid = wp.isfinite(hit) and hit >= 0.0
    value = wp.where(valid, hit + near_ray[pixel], 0.0)
    axial = value * cosine[pixel]
    discard = (axial > far_m) or (not inside[pixel])
    depth[ray_id] = wp.where(valid and not discard, value, 0.0)


def launch_pose_rays(cache: DeviceRayCache, poses: np.ndarray) -> Any | None:
    """Patch poses and generate all environment rays on the current stream."""
    stream = ray_stream(cache.poses.device)
    host_poses = np.ascontiguousarray(poses, dtype=np.float32).reshape(-1)
    with _scoped_stream(stream):
        cache.poses.assign(host_poses)
        wp.launch(
            _generate_world_rays,
            dim=cache.origin_world.shape[0],
            inputs=[cache.poses, cache.origin_cam, cache.direction_cam,
                    cache.near_ray],
            outputs=[cache.origin_world, cache.direction_world],
            device=cache.poses.device,
            stream=stream,
        )
    return stream


def launch_depth_epilogue(
    cache: DeviceRayCache,
    far_m: float,
    stream: Any | None,
) -> None:
    """Fuse hit validation and axial near/far/inside clipping in place."""
    wp.launch(
        _depth_epilogue,
        dim=cache.distance.shape[0],
        inputs=[cache.distance, cache.near_ray, cache.cosine, cache.inside,
                np.float32(far_m)],
        outputs=[cache.distance],
        device=cache.distance.device,
        stream=stream,
    )


def download_depth(
    cache: DeviceRayCache,
    stream: Any | None,
    single: bool,
) -> np.ndarray:
    """Synchronize the producing stream before the graph-external D2H."""
    with _scoped_stream(stream):
        wp.synchronize()
    depth = cache.distance.numpy().reshape(
        cache.env_count, cache.height, cache.width,
    )
    return depth[0] if single else depth
