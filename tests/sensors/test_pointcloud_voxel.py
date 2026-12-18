"""CPU golden and CUDA equivalence tests for world-space voxel mean."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.geometry import pointcloud_pipeline_cuda as pipeline
from sensetwin.sensors.geometry.fps_batch import farthest_point_sample_batch
from sensetwin.sensors.geometry.pointcloud_voxel import voxel_mean

BOUNDS = ((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))


def _inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz = np.array([
        [1.20, -0.20, 0.20], [-0.20, 1.20, -1.20],
        [1.21, -0.21, 0.21], [0.10, 0.10, 0.10],
        [-1.20, -1.20, 1.20], [0.11, 0.11, 0.11],
    ], dtype=np.float32)
    rgb = np.array([
        [0, 0, 0], [255, 255, 255], [1, 1, 1],
        [10, 20, 30], [4, 8, 12], [11, 21, 31],
    ], dtype=np.uint8)
    source = np.array([2, 1, 0, 3, 1, 2], dtype=np.uint8)
    return xyz, rgb, source


def test_reference_voxel_mean_golden_and_internal_counts() -> None:
    result = voxel_mean(*_inputs(), 1.0)

    np.testing.assert_allclose(result.xyz, [
        [-0.20, 1.20, -1.20], [1.205, -0.205, 0.205],
        [0.105, 0.105, 0.105], [-1.20, -1.20, 1.20],
    ], rtol=0, atol=1e-7)
    np.testing.assert_array_equal(result.rgb, [
        [255, 255, 255], [0, 0, 0], [10, 20, 30], [4, 8, 12],
    ])
    np.testing.assert_array_equal(result.source_ids, [1, 2, 3, 1])
    np.testing.assert_array_equal(result.counts, [1, 2, 2, 1])
    assert result.counts.dtype == np.uint32
    assert result.xyz.dtype == np.float32
    assert result.rgb.dtype == np.uint8


def test_inclusive_boundary_snap_keeps_adjacent_float32_values() -> None:
    boundary = np.float32(1.0)
    below = np.nextafter(boundary, np.float32(-np.inf))
    above = np.nextafter(boundary, np.float32(np.inf))
    xyz = np.array([[below, 0, 0], [above, 0, 0]], dtype=np.float32)
    rgb = np.zeros((2, 3), dtype=np.uint8)
    source = np.array([0, 1], dtype=np.uint8)

    result = voxel_mean(xyz, rgb, source, 1.0)

    np.testing.assert_array_equal(result.counts, [2])
    np.testing.assert_array_equal(result.rgb, [[0, 0, 0]])


def test_round_half_to_even_applies_to_each_colour_channel() -> None:
    xyz = np.zeros((4, 3), dtype=np.float32)
    rgb = np.array([[0, 0, 0], [1, 3, 255], [0, 0, 0], [1, 3, 255]],
                   dtype=np.uint8)
    source = np.zeros(4, dtype=np.uint8)

    result = voxel_mean(xyz, rgb, source, 1.0)

    np.testing.assert_array_equal(result.rgb, [[0, 2, 128]])
    np.testing.assert_array_equal(result.counts, [4])


@pytest.mark.parametrize("leaf", [0.0, -1.0, np.nan, np.inf])
def test_invalid_leaf_is_rejected(leaf: float) -> None:
    with pytest.raises(ValueError, match="leaf"):
        voxel_mean(*_inputs(), leaf)


def test_empty_reference_keeps_internal_shapes() -> None:
    result = voxel_mean(
        np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8),
        np.zeros((0,), np.uint8), 1.0,
    )
    assert result.counts.shape == (0,)
    assert result.xyz.shape == (0, 3)
    assert result.rgb.shape == (0, 3)


def _cuda_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is unavailable")
def test_cuda_voxel_mean_matches_reference_and_caches_grid() -> None:
    import torch

    xyz, rgb, source = _inputs()
    cloud = pipeline.DeviceCloud(
        torch.as_tensor(xyz, device="cuda"),
        torch.as_tensor(rgb, device="cuda"),
        torch.as_tensor(source, device="cuda"), ("scene", "wrist"),
    )
    pipeline._voxel_params.cache_clear()

    first = pipeline.voxel_mean_device(cloud, BOUNDS, 1.0)
    second = pipeline.voxel_mean_device(cloud, BOUNDS, 1.0)
    expected = voxel_mean(xyz, rgb, source, 1.0)

    np.testing.assert_allclose(first.xyz.cpu().numpy(), expected.xyz,
                               rtol=0, atol=2e-7)
    np.testing.assert_array_equal(first.rgb.cpu().numpy(), expected.rgb)
    np.testing.assert_array_equal(first.source_ids.cpu().numpy(),
                                  expected.source_ids)
    np.testing.assert_array_equal(first.counts.cpu().numpy(), expected.counts)
    np.testing.assert_array_equal(second.counts.cpu().numpy(), expected.counts)
    assert pipeline._voxel_params.cache_info().hits == 1


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is unavailable")
def test_cuda_empty_voxel_mean_keeps_shapes() -> None:
    import torch

    cloud = pipeline.DeviceCloud(
        torch.zeros((0, 3), device="cuda"),
        torch.zeros((0, 3), dtype=torch.uint8, device="cuda"),
        torch.zeros((0,), dtype=torch.uint8, device="cuda"), (),
    )
    result = pipeline.voxel_mean_device(cloud, BOUNDS, 1.0)
    assert result.xyz.shape == (0, 3)
    assert result.counts.shape == (0,)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("seed", [1, 7, 19])
def test_cuda_duplicate_keys_keep_first_input_source(seed: int) -> None:
    import torch

    rng = np.random.default_rng(seed)
    xyz = rng.integers(0, 5, (40, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, (40, 3), dtype=np.uint8)
    source = rng.integers(0, 4, 40, dtype=np.uint8)
    cloud = pipeline.DeviceCloud(
        torch.as_tensor(xyz, device="cuda"),
        torch.as_tensor(rgb, device="cuda"),
        torch.as_tensor(source, device="cuda"), ("scene", "wrist"),
    )

    actual = pipeline.voxel_mean_device(cloud, BOUNDS, 1.0)
    expected = voxel_mean(xyz, rgb, source, 1.0)

    np.testing.assert_allclose(actual.xyz.cpu().numpy(), expected.xyz,
                               rtol=0, atol=2e-7)
    np.testing.assert_array_equal(actual.rgb.cpu().numpy(), expected.rgb)
    np.testing.assert_array_equal(actual.source_ids.cpu().numpy(),
                                  expected.source_ids)
    np.testing.assert_array_equal(actual.counts.cpu().numpy(), expected.counts)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is unavailable")
def test_cuda_batched_fps_matches_reference_indices() -> None:
    import torch

    clouds = tuple(
        np.random.default_rng(seed).normal(size=(count, 3)).astype(np.float32)
        for seed, count in ((3, 640), (4, 700), (5, 800))
    )
    devices = tuple(
        pipeline.DeviceCloud(
            torch.as_tensor(xyz, device="cuda"),
            torch.zeros((xyz.shape[0], 3), dtype=torch.uint8, device="cuda"),
            torch.zeros(xyz.shape[0], dtype=torch.uint8, device="cuda"),
            ("scene",),
        )
        for xyz in clouds
    )

    actual = pipeline.sample_device_clouds(
        devices, 128, seed=0, use_fps=True,
    )
    expected = farthest_point_sample_batch(
        clouds, 128, seed=0, backend="reference",
    )

    for cloud, selected, xyz in zip(actual, expected, clouds, strict=True):
        np.testing.assert_array_equal(cloud.xyz.cpu().numpy(), xyz[selected])


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is unavailable")
def test_cuda_fps_prepool_preserves_numpy_seed_mapping() -> None:
    import torch

    xyz = np.random.default_rng(31).normal(size=(25001, 3)).astype(np.float32)
    cloud = pipeline.DeviceCloud(
        torch.as_tensor(xyz, device="cuda"),
        torch.zeros((25001, 3), dtype=torch.uint8, device="cuda"),
        torch.zeros(25001, dtype=torch.uint8, device="cuda"), ("scene",),
    )

    actual = pipeline.sample_device_clouds((cloud,), 128, seed=7, use_fps=True)
    expected = farthest_point_sample_batch((xyz,), 128, seed=7)[0]

    np.testing.assert_array_equal(actual[0].xyz.cpu().numpy(), xyz[expected])
