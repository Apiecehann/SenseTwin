"""Batched farthest-point sampling keeps the serial contract."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sensetwin.sensors.geometry import fps_batch
from sensetwin.sensors.geometry.geometry_3d import (
    farthest_point_sample,
)


def _cloud(seed: int, count: int = 640) -> np.ndarray:
    return np.random.default_rng(seed).normal(
        size=(count, 3),
    ).astype(np.float32)


def test_batch_falls_back_to_serial_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fps_batch, "_cuda_available", lambda: False)
    clouds = (_cloud(1), _cloud(2, 900))

    output = fps_batch.farthest_point_sample_batch(
        clouds,
        128,
        batch_limit=1,
    )

    expected = tuple(
        farthest_point_sample(cloud, 128)
        for cloud in clouds
    )
    assert all(
        np.array_equal(actual, wanted)
        for actual, wanted in zip(output, expected, strict=True)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="batched FPS GPU path requires CUDA",
)
def test_batch_matches_serial_on_cuda() -> None:
    fps_batch._batch_function()
    clouds = (_cloud(3), _cloud(4, 700), _cloud(5, 800))

    output = fps_batch.farthest_point_sample_batch(
        clouds,
        128,
        batch_limit=2,
    )

    expected = tuple(
        farthest_point_sample(cloud, 128)
        for cloud in clouds
    )
    assert all(
        np.array_equal(actual, wanted)
        for actual, wanted in zip(output, expected, strict=True)
    )


def test_batch_rejects_invalid_sizes() -> None:
    with pytest.raises(ValueError, match="positive"):
        fps_batch.farthest_point_sample_batch((), 0)
    with pytest.raises(ValueError, match="batch_limit"):
        fps_batch.farthest_point_sample_batch(
            (),
            1,
            batch_limit=0,
        )


@pytest.mark.parametrize(
    "clouds",
    [
        (_cloud(11),),
        (_cloud(12), _cloud(13, 700)),
        (np.zeros((0, 3), dtype=np.float32),),
        (np.zeros((640, 3), dtype=np.float32),),
        (_cloud(14), np.zeros((700, 3), dtype=np.float32)),
        (
            np.repeat(
                np.array([[1, 0, 0]], dtype=np.float32),
                640,
                axis=0,
            ),
        ),
        (_cloud(35, 25001),),
    ],
    ids=["one", "many", "empty", "duplicates", "mixed", "tie", "prepool"],
)
def test_cpu_batch_preserves_reference_indices(
    monkeypatch: pytest.MonkeyPatch,
    clouds: tuple[np.ndarray, ...],
) -> None:
    monkeypatch.setattr(fps_batch, "_cuda_available", lambda: False)

    actual = fps_batch.farthest_point_sample_batch(clouds, 128, seed=7)
    expected = tuple(
        farthest_point_sample(cloud, 128, seed=7)
        for cloud in clouds
    )

    assert all(
        np.array_equal(got, wanted)
        for got, wanted in zip(actual, expected, strict=True)
    )


def test_prepool_preserves_seed_choice_and_mapping() -> None:
    cloud = _cloud(21, 25001)
    expected = np.random.default_rng(7).choice(
        25001,
        size=24000,
        replace=False,
    )

    pooled, mapping = fps_batch._prepool(cloud, 128, seed=7)

    assert np.array_equal(mapping, expected)
    assert np.array_equal(pooled, cloud[expected])


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="persistent FPS kernel requires CUDA",
)
@pytest.mark.parametrize(
    "clouds",
    [
        (_cloud(31),),
        (_cloud(32), _cloud(33, 700)),
        (np.zeros((0, 3), dtype=np.float32),),
        (np.zeros((640, 3), dtype=np.float32),),
        (_cloud(34), np.zeros((700, 3), dtype=np.float32)),
        (np.repeat(np.array([[1, 0, 0]], dtype=np.float32), 640, axis=0),),
        (_cloud(35, 25001),),
    ],
    ids=["one", "many", "empty", "duplicates", "mixed", "tie", "prepool"],
)
def test_persistent_kernel_matches_reference_indices(
    clouds: tuple[np.ndarray, ...],
) -> None:
    fps_batch._batch_function()
    actual = fps_batch.farthest_point_sample_batch(clouds, 128, seed=7)
    expected = tuple(
        farthest_point_sample(cloud, 128, seed=7)
        for cloud in clouds
    )

    assert all(
        np.array_equal(got, wanted)
        for got, wanted in zip(actual, expected, strict=True)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="persistent FPS kernel requires CUDA",
)
def test_warp_launcher_executes_without_public_fallback() -> None:
    clouds = (_cloud(41, 640), _cloud(42, 700))
    points, valid = fps_batch._padded_batch(clouds, (0, 1))
    device_points = torch.as_tensor(points, dtype=torch.float32, device="cuda")
    device_valid = torch.as_tensor(valid, dtype=torch.bool, device="cuda")

    selected = fps_batch._batch_function()(
        device_points,
        device_valid,
        128,
    ).cpu().numpy()
    expected = tuple(farthest_point_sample(cloud, 128) for cloud in clouds)

    assert all(
        np.array_equal(actual, wanted)
        for actual, wanted in zip(selected, expected, strict=True)
    )
