"""CPU structure and CUDA equivalence checks for Device BVH rays."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sensetwin.sensors.vision.bvh_depth import BvhDepthCaster, _world_rays_cpu
from sensetwin.sensors.vision.bvh_ray_cache import (
    DeviceRayCache,
    download_depth,
    launch_depth_epilogue,
    launch_pose_rays,
)
from sensetwin.sensors.vision.lens import LensModel

_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Device BVH ray equivalence requires CUDA",
)


def _lens(width: int = 6, height: int = 4) -> LensModel:
    return LensModel(
        mode="perspective",
        width=width,
        height=height,
        focal_length=18.0,
        horizontal_aperture=24.0,
    )


def _poses() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, -2.0, 0.5, 0.1, -0.2, 0.3, 0.9],
            [-0.5, 0.25, 1.0, 0.0, 0.70710677, 0.0, 0.70710677],
        ],
        dtype=np.float32,
    )


def _cache(
    device: str,
    *,
    env_count: int = 3,
    near_m: float = 0.05,
    inside: np.ndarray | None = None,
) -> DeviceRayCache:
    lens = _lens()
    caster = BvhDepthCaster()
    origin, direction, _ = caster._camera_rays(lens)
    return DeviceRayCache.build(
        key=(),
        origin_cam=origin,
        direction_cam=direction,
        inside=np.ones((lens.height, lens.width), dtype=bool)
        if inside is None else inside,
        near_m=near_m,
        env_count=env_count,
        height=lens.height,
        width=lens.width,
        device=device,
    )


def _assert_ray_equivalence(device: str) -> None:
    cache = _cache(device)
    poses = _poses()
    expected_origin, expected_direction, expected_world = _world_rays_cpu(
        poses, cache.origin_cam.numpy(), cache.direction_cam.numpy(),
        cache.near_ray.numpy(),
    )
    pointer = cache.poses.ptr
    stream = launch_pose_rays(cache, poses)
    np.testing.assert_allclose(
        cache.origin_world.numpy(), expected_origin, rtol=0.0, atol=2e-6,
    )
    np.testing.assert_allclose(
        cache.direction_world.numpy(), expected_direction, rtol=0.0,
        atol=2e-6,
    )
    np.testing.assert_array_equal(cache.world.numpy(), expected_world)
    assert cache.poses.ptr == pointer
    moved = poses.copy()
    moved[:, 2] += 0.75
    launch_pose_rays(cache, moved)
    assert cache.poses.ptr == pointer
    assert not np.allclose(cache.origin_world.numpy(), expected_origin)
    download_depth(cache, stream, False)


def _raw_hits() -> np.ndarray:
    base = np.array(
        [
            1.0, -1.0, np.nan, np.inf, 10.0, 0.25,
            0.50, 0.75, 1.25, 2.0, 3.0, 4.0,
            1.0, -1.0, np.nan, np.inf, 10.0, 0.25,
            0.50, 0.75, 1.25, 2.0, 3.0, 4.0,
        ],
        dtype=np.float32,
    )
    return np.tile(base, 3)


def _expected_depth(cache: DeviceRayCache, raw: np.ndarray) -> np.ndarray:
    valid = np.isfinite(raw) & (raw >= 0.0)
    near = np.tile(cache.near_ray.numpy(), cache.env_count)
    cosine = np.tile(cache.cosine.numpy(), cache.env_count)
    depth = np.where(valid, raw + near, 0.0)
    depth = depth.astype(np.float32)
    axial = depth * cosine
    inside = np.tile(cache.inside.numpy(), cache.env_count).reshape(
        cache.env_count, cache.height, cache.width,
    )
    flat = depth.reshape(-1)
    flat[(axial > 5.0) | (~inside.reshape(-1))] = 0.0
    return flat.reshape(inside.shape)


def _assert_epilogue_equivalence(device: str) -> None:
    lens = _lens()
    inside = np.ones((lens.height, lens.width), dtype=bool)
    inside[0, 0] = False
    inside[-1, -1] = False
    cache = _cache(device, inside=inside)
    raw = _raw_hits()
    expected = _expected_depth(cache, raw)
    stream = launch_pose_rays(cache, _poses())
    cache.distance.assign(raw)
    launch_depth_epilogue(cache, 5.0, stream)
    actual = download_depth(cache, stream, False)
    np.testing.assert_array_equal(actual != 0.0, expected != 0.0)
    np.testing.assert_array_equal(actual, expected)
    single = download_depth(cache, stream, True)
    assert single.shape == (cache.height, cache.width)
    np.testing.assert_array_equal(single, actual[0])


def test_cpu_world_ray_kernel_matches_cpu_assembler() -> None:
    _assert_ray_equivalence("cpu")


def test_cpu_depth_epilogue_preserves_values_and_mask() -> None:
    _assert_epilogue_equivalence("cpu")


@_CUDA
def test_cuda_world_ray_kernel_matches_cpu_assembler() -> None:
    _assert_ray_equivalence("cuda:0")


@_CUDA
def test_cuda_depth_epilogue_preserves_values_and_mask() -> None:
    _assert_epilogue_equivalence("cuda:0")


def test_device_cache_reuses_pose_only_and_invalidate_inputs_rebuild() -> None:
    caster = BvhDepthCaster()
    model = SimpleNamespace(device="cpu")
    stage = object()
    poses = _poses()[:1]
    caster._vis_cache_key = ("visibility-1",)
    first = caster._device_rays(_lens(), poses, 0.05, 5.0, model, stage)
    same = caster._device_rays(_lens(), poses + 1.0, 0.05, 5.0,
                               model, stage)
    assert same is first
    changed = caster._device_rays(_lens(), poses, 0.10, 5.0, model, stage)
    assert changed is not first
    changed = caster._device_rays(_lens(), poses, 0.05, 4.0, model, stage)
    assert changed is not first
    changed = caster._device_rays(_lens(), poses[:0], 0.05, 5.0,
                                  model, stage)
    assert changed is not first
    caster._vis_cache_key = ("visibility-2",)
    changed = caster._device_rays(_lens(), poses, 0.05, 5.0, model, stage)
    assert changed is not first
    changed = caster._device_rays(_lens(), poses, 0.05, 5.0, model, object())
    assert changed is not first
    changed = caster._device_rays(_lens(8, 4), poses, 0.05, 5.0,
                                  model, stage)
    assert changed is not first
    caster.invalidate_dynamic()
    assert caster._device_ray_cache is changed
    caster.invalidate()
    assert caster._device_ray_cache is None


def test_non_pinhole_cast_keeps_legacy_path(monkeypatch, caplog) -> None:
    caplog.set_level("INFO", logger="sensetwin.sensors.vision.bvh_depth")
    caster = BvhDepthCaster()
    model = SimpleNamespace(device="cpu")
    monkeypatch.setattr(caster, "_ensure_bvh", lambda *a, **k: None)
    monkeypatch.setattr(
        caster, "_ensure_visibility_and_static_mesh", lambda *a, **k: None,
    )
    monkeypatch.setattr(caster, "_cast_legacy", lambda *a: "legacy")
    monkeypatch.setattr(caster, "_cast_device", lambda *a: pytest.fail())
    lens = LensModel(
        mode="fisheye_equidistant", width=6, height=4,
        focal_length=18.0, horizontal_aperture=24.0,
    )
    result = caster.cast(lens, _poses()[:1], model=model, state=object(),
                          use_usd_visuals=False)
    assert result == "legacy"
    assert "lens=fisheye_equidistant rays=legacy" in caplog.text


def test_legacy_world_rays_preserve_non_pinhole_formula() -> None:
    from sensetwin.sensors.vision.bvh_depth import _quat_xyzw_to_rotmat

    lens = LensModel(
        mode="fisheye_equidistant", width=6, height=4,
        focal_length=18.0, horizontal_aperture=24.0,
    )
    origin, direction, _ = BvhDepthCaster()._camera_rays(lens)
    poses = _poses()
    cosine = np.clip(-direction[:, 2], 1e-4, 1.0).astype(np.float32)
    near = (0.05 / cosine).astype(np.float32)
    actual = _world_rays_cpu(poses, origin, direction, near)
    expected_origin = np.empty_like(actual[0])
    expected_direction = np.empty_like(actual[1])
    for env in range(len(poses)):
        rotation = _quat_xyzw_to_rotmat(poses[env, 3:7])
        ray_direction = direction @ rotation.T
        ray_origin = origin @ rotation.T + poses[env, :3][None, :]
        ray_origin = ray_origin + ray_direction * near[:, None]
        section = slice(env * len(origin), (env + 1) * len(origin))
        expected_origin[section] = ray_origin
        expected_direction[section] = ray_direction
    np.testing.assert_array_equal(actual[0], expected_origin)
    np.testing.assert_array_equal(actual[1], expected_direction)
    np.testing.assert_array_equal(
        actual[2],
        np.repeat(np.arange(len(poses), dtype=np.int32), len(origin)),
    )


@_CUDA
def test_cuda_bvh_depth_matches_legacy_cpu_ray_path() -> None:
    import newton
    import warp as wp

    builder = newton.ModelBuilder()
    for _ in range(2):
        sub = newton.ModelBuilder()
        body = sub.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, -0.95), wp.quat_identity()),
        )
        sub.add_shape_box(body, hx=0.30, hy=0.30, hz=0.05)
        builder.add_world(sub)
    model = builder.finalize(device="cuda:0")
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    lens = _lens(16, 16)
    poses = _poses()[:2].copy()
    poses[1, :3] = (0.0, 0.0, 0.0)
    caster = BvhDepthCaster()
    actual = caster.cast(
        lens, poses, near_m=0.05, far_m=1.0, step_id=7,
        model=model, state=state, use_usd_visuals=False,
    )
    expected = caster.cast(
        lens, poses, near_m=0.05, far_m=1.0, step_id=7,
        model=model, state=state, use_usd_visuals=False,
        use_device_rays=False,
    )
    np.testing.assert_array_equal(actual != 0.0, expected != 0.0)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-5)
