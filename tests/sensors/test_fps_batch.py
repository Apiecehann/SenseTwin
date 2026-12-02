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
