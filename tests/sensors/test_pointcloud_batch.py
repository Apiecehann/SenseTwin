"""CPU golden, hard-failure and CUDA equivalence checks for batched fusion."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.geometry import pointcloud_batch
from sensetwin.sensors.geometry import pointcloud_batch_cuda
from sensetwin.sensors.geometry.geometry_3d import (
    CameraViewSample,
    fuse_multiview_pointcloud,
    fuse_multiview_pointcloud_batch,
)
from sensetwin.sensors.vision.lens import LensModel

BOUNDS = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
FIXTURE = (
    Path(__file__).parents[1]
    / "fixtures" / "pointcloud_batch_reference.npz"
)


def _quaternion(z: float, y: float, x: float) -> np.ndarray:
    cz, sz = np.cos(z / 2), np.sin(z / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    cx, sx = np.cos(x / 2), np.sin(x / 2)
    return np.array([
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
        cx * cy * cz + sx * sy * sz,
    ])


def _view(name: str, index: int, depth_kind: str = "ray_distance",
          max_range: float = 3.0) -> CameraViewSample:
    lens = LensModel(
        mode="perspective", focal_length=0.012, horizontal_aperture=0.02,
        width=4, height=3, principal_point=(2.0, 1.5),
    )
    depth = np.array([
        [1.10, 1.05, 1.02, 1.08],
        [0.95, 1.00, 0.98, 1.03],
        [1.12, 1.07, 1.09, 1.11],
    ], dtype=np.float32)
    depth[0, 0] = 0.0
    depth[1, 1] = np.nan
    depth[2, 3] = 4.0
    if depth_kind == "z":
        depth[0, 1] = -depth[0, 1]
    rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    rgb = (rgb + index * 17).astype(np.uint8)
    pose = np.concatenate([
        np.array([0.05 * index, -0.03 * index, 0.02 * index]),
        _quaternion(0.11 * index, -0.07 * index, 0.09 * index),
    ])
    return CameraViewSample(
        name=name, rgb=rgb, depth=depth, pose_w=pose, lens=lens,
        max_range=max_range, depth_kind=depth_kind,
    )


def _groups() -> tuple[tuple[CameraViewSample, ...], ...]:
    return (
        (_view("scene", 0), _view("wrist", 1, "z", 1.2)),
        (_view("scene", 2), _view("wrist", 3, "z", 1.2)),
    )


def _assert_cloud(actual, expected) -> None:
    np.testing.assert_array_equal(actual.rgb, expected.rgb)
    np.testing.assert_array_equal(actual.source_ids, expected.source_ids)
    assert actual.source_names == expected.source_names
    assert actual.bounds == expected.bounds
    assert actual.xyz.dtype == np.float32
    assert actual.rgb.dtype == np.uint8
    assert actual.source_ids.dtype == np.uint8


def test_reference_matches_pre_batch_cpu_golden() -> None:
    groups = _groups()
    clouds = fuse_multiview_pointcloud_batch(
        groups, bounds=BOUNDS, voxel_leaf_m=0.15, backend="reference",
    )
    with np.load(FIXTURE) as golden:
        for index, cloud in enumerate(clouds):
            np.testing.assert_array_equal(cloud.xyz, golden[f"{index}:xyz"])
            np.testing.assert_array_equal(cloud.rgb, golden[f"{index}:rgb"])
            np.testing.assert_array_equal(
                cloud.source_ids, golden[f"{index}:source_ids"],
            )
            assert cloud.source_names == tuple(golden[f"{index}:source_names"])
            np.testing.assert_array_equal(
                cloud.bounds, golden[f"{index}:bounds"],
            )


def test_reference_batch_equals_individual_calls() -> None:
    groups = _groups()
    batched = fuse_multiview_pointcloud_batch(
        groups, bounds=BOUNDS, voxel_leaf_m=0.0, backend="reference",
    )
    for group, cloud in zip(groups, batched, strict=True):
        single = fuse_multiview_pointcloud(
            group, bounds=BOUNDS, voxel_leaf_m=0.0, backend="reference",
        )
        _assert_cloud(cloud, single)


def test_reference_empty_group_keeps_contract() -> None:
    cloud = fuse_multiview_pointcloud(
        (), bounds=BOUNDS, backend="reference",
    )
    assert cloud.num_points == 0
    assert cloud.xyz.shape == (0, 3)
    assert cloud.rgb.shape == (0, 3)
    assert cloud.source_ids.shape == (0,)
    assert cloud.source_names == ()


def test_reference_pipeline_never_imports_torch(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    clouds = fuse_multiview_pointcloud_batch(
        _groups(), bounds=BOUNDS, voxel_leaf_m=0.15, num_points=4,
        use_fps=True, backend="reference",
    )
    assert [cloud.num_points for cloud in clouds] == [4, 4]


def test_default_gpu_failure_never_falls_back(monkeypatch) -> None:
    def fail():
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(pointcloud_batch, "_require_cuda", fail)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        fuse_multiview_pointcloud((_view("scene", 0),), bounds=BOUNDS)


@pytest.mark.parametrize(
    "error", [RuntimeError("launch failed"), MemoryError("CUDA OOM")],
)
def test_gpu_execution_failure_is_contextual(monkeypatch, error) -> None:
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0))

    def fail(key):
        raise error

    monkeypatch.setattr(
        pointcloud_batch, "_require_cuda", lambda: fake_torch,
    )
    monkeypatch.setattr(pointcloud_batch_cuda, "_cached_device_batch", fail)
    message = f"GPU fusion failed: {error}"
    with pytest.raises(RuntimeError, match=message) as caught:
        fuse_multiview_pointcloud((_view("scene", 0),), bounds=BOUNDS)
    assert caught.value.__cause__ is error


def test_invalid_backend_is_rejected() -> None:
    with pytest.raises(ValueError, match="backend"):
        fuse_multiview_pointcloud(
            (), bounds=BOUNDS, backend="auto",
        )


def test_gpu_voxel_failure_is_contextual(monkeypatch) -> None:
    error = RuntimeError("voxel kernel failed")
    monkeypatch.setattr(
        pointcloud_batch, "_require_cuda",
        lambda: SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0)),
    )

    def fake_fuse(*args, **kwargs):
        return (object(),)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(
        pointcloud_batch, "fuse_cuda_depth_views_device", fake_fuse,
    )
    monkeypatch.setattr(pointcloud_batch, "_device_voxel", fail)
    with pytest.raises(RuntimeError, match="voxel/sampling failed") as caught:
        fuse_multiview_pointcloud_batch(
            ((_view("scene", 0),),), bounds=BOUNDS, voxel_leaf_m=0.15,
        )
    assert caught.value.__cause__ is error


def _cuda_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is unavailable")
def test_cuda_batch_matches_reference_and_reuses_static_rays() -> None:
    pointcloud_batch_cuda._cached_device_batch.cache_clear()
    groups = _groups()
    reference = fuse_multiview_pointcloud_batch(
        groups, bounds=BOUNDS, voxel_leaf_m=0.15, backend="reference",
    )
    actual = fuse_multiview_pointcloud_batch(
        groups, bounds=BOUNDS, voxel_leaf_m=0.15,
    )
    for cuda_cloud, cpu_cloud in zip(actual, reference, strict=True):
        assert cuda_cloud.num_points == cpu_cloud.num_points
        np.testing.assert_allclose(
            cuda_cloud.xyz, cpu_cloud.xyz, rtol=2e-6, atol=2e-6,
        )
        _assert_cloud(cuda_cloud, cpu_cloud)
    assert pointcloud_batch_cuda._cached_device_batch.cache_info().hits == 0

    changed = tuple(
        tuple(
            replace(
                view, depth=view.depth * 0.99,
                pose_w=view.pose_w + np.array(
                    [0.01, 0.0, 0.0, 0, 0, 0, 0]
                ),
            )
            for view in group
        )
        for group in groups
    )
    expected = fuse_multiview_pointcloud_batch(
        changed, bounds=BOUNDS, voxel_leaf_m=0.0, backend="reference",
    )
    updated = fuse_multiview_pointcloud_batch(
        changed, bounds=BOUNDS, voxel_leaf_m=0.0,
    )
    for cuda_cloud, cpu_cloud in zip(updated, expected, strict=True):
        assert cuda_cloud.num_points == cpu_cloud.num_points
        np.testing.assert_allclose(
            cuda_cloud.xyz, cpu_cloud.xyz, rtol=2e-6, atol=2e-6,
        )
        _assert_cloud(cuda_cloud, cpu_cloud)
    assert pointcloud_batch_cuda._cached_device_batch.cache_info().hits == 1


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is unavailable")
def test_cuda_voxel_then_fps_matches_reference() -> None:
    groups = _groups()
    expected = fuse_multiview_pointcloud_batch(
        groups, bounds=BOUNDS, voxel_leaf_m=0.15, num_points=4,
        use_fps=True, backend="reference",
    )
    actual = fuse_multiview_pointcloud_batch(
        groups, bounds=BOUNDS, voxel_leaf_m=0.15, num_points=4,
        use_fps=True,
    )
    for cuda_cloud, cpu_cloud in zip(actual, expected, strict=True):
        np.testing.assert_allclose(cuda_cloud.xyz, cpu_cloud.xyz,
                                   rtol=2e-6, atol=2e-6)
        _assert_cloud(cuda_cloud, cpu_cloud)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is unavailable")
def test_cuda_empty_views_match_reference_with_sampling() -> None:
    empty = replace(_view("empty", 0), depth=np.zeros((3, 4), np.float32))
    expected = fuse_multiview_pointcloud(
        (empty,), bounds=BOUNDS, voxel_leaf_m=0.15, num_points=8,
        use_fps=True, backend="reference",
    )
    actual = fuse_multiview_pointcloud(
        (empty,), bounds=BOUNDS, voxel_leaf_m=0.15, num_points=8,
        use_fps=True,
    )
    assert actual.num_points == expected.num_points == 0
    _assert_cloud(actual, expected)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is unavailable")
def test_cuda_sampling_copies_only_final_clouds(monkeypatch) -> None:
    copied = []
    original = pointcloud_batch.host_cloud

    def record(cloud):
        copied.append(cloud.xyz.shape[0])
        return original(cloud)

    monkeypatch.setattr(pointcloud_batch, "host_cloud", record)
    clouds = fuse_multiview_pointcloud_batch(
        _groups(), bounds=BOUNDS, voxel_leaf_m=0.15, num_points=4,
        use_fps=True,
    )

    assert [cloud.num_points for cloud in clouds] == [4, 4]
    assert copied == [4, 4]
