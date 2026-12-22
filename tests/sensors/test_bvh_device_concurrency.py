"""Concurrent Device BVH casts must not share intermediate depth results."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import numpy as np

import sensetwin.sensors.vision.bvh_depth as bvh_module
from sensetwin.sensors.vision.bvh_depth import BvhDepthCaster
from sensetwin.sensors.vision.bvh_ray_cache import DeviceRayCache
from sensetwin.sensors.vision.lens import LensModel


def _lens() -> LensModel:
    return LensModel(
        mode="perspective", width=2, height=1,
        focal_length=18.0, horizontal_aperture=24.0,
    )


def _pose(depth: float) -> np.ndarray:
    return np.array(
        [[0.0, 0.0, depth, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32,
    )


def _cache() -> DeviceRayCache:
    lens = _lens()
    origin, direction, inside = BvhDepthCaster()._camera_rays(lens)
    return DeviceRayCache.build(
        key=(), origin_cam=origin, direction_cam=direction, inside=inside,
        near_m=0.05, env_count=1, height=lens.height, width=lens.width,
        device="cpu",
    )


def test_concurrent_casts_keep_each_pose_depth(monkeypatch) -> None:
    caster = BvhDepthCaster()
    cache = _cache()
    model = SimpleNamespace(device="cpu")
    barrier = threading.Barrier(2)
    second_started = threading.Event()
    guard = threading.Lock()
    active = 0
    max_active = 0

    def synchronize_stage() -> None:
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        try:
            assert second_started.wait(timeout=1.0)
            barrier.wait(timeout=0.2)
        except threading.BrokenBarrierError:
            pass
        finally:
            with guard:
                active -= 1

    def launch_poses(ray_cache, poses) -> None:
        ray_cache.poses.assign(np.asarray(poses, dtype=np.float32).reshape(-1))
        synchronize_stage()

    def trace(*args, **kwargs) -> None:
        depth = float(cache.poses.numpy()[2])
        cache.distance.assign(
            np.full(cache.distance.shape[0], depth, dtype=np.float32),
        )
        synchronize_stage()

    def download(ray_cache, stream, single) -> np.ndarray:
        synchronize_stage()
        depth = ray_cache.distance.numpy().reshape(1, 1, 2).copy()
        return depth[0] if single else depth

    monkeypatch.setattr(caster, "_device_rays", lambda *args: cache)
    monkeypatch.setattr(bvh_module, "validate_ray_cache", lambda *args: None)
    monkeypatch.setattr(bvh_module, "launch_pose_rays", launch_poses)
    monkeypatch.setattr(bvh_module, "launch_depth_epilogue",
                        lambda *args: synchronize_stage())
    monkeypatch.setattr(bvh_module, "download_depth", download)
    monkeypatch.setattr(caster, "_trace", trace)

    def cast(depth: float) -> np.ndarray:
        if depth == 2.0:
            second_started.set()
        return caster._cast_device(
            _lens(), _pose(depth), True, 0.05, 5.0, model, None,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cast, 1.0)
        second = pool.submit(cast, 2.0)
        np.testing.assert_array_equal(first.result(timeout=5.0),
                                      np.full((1, 2), 1.0, np.float32))
        np.testing.assert_array_equal(second.result(timeout=5.0),
                                      np.full((1, 2), 2.0, np.float32))
    assert max_active == 1
