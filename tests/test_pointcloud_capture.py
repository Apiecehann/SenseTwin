"""Bounded per-environment point-cloud capture."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from sensetwin.envs import pointcloud_capture
from sensetwin.sensors.geometry.geometry_3d import FusedPointCloud


def _dense(env_index: int) -> FusedPointCloud:
    return FusedPointCloud(
        xyz=np.arange(6, dtype=np.float32).reshape(2, 3) + env_index,
        rgb=np.full((2, 3), 128, dtype=np.uint8),
        source_ids=np.zeros((2,), dtype=np.uint8),
        source_names=("scene",),
        bounds=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
    )


def test_capture_preserves_order_and_bounds_workers(monkeypatch) -> None:
    lock = threading.Lock()
    running = 0
    peak = 0

    def fake_capture(env, *, env_index, **kwargs):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.02)
        with lock:
            running -= 1
        return (), _dense(env_index), None

    monkeypatch.setattr(
        pointcloud_capture,
        "capture_multiview_3d",
        fake_capture,
    )
    output = pointcloud_capture.capture_pointclouds(
        object(),
        (2, 0, 1),
        sensed={},
        num_points=2,
        max_workers=2,
    )

    assert [item.env_index for item in output] == [2, 0, 1]
    assert peak == 2
    assert all(item.points is not None for item in output)
    assert all(item.points.shape == (2, 6) for item in output)


def test_only_requested_dense_artifacts_are_retained(monkeypatch) -> None:
    def fake_capture(env, *, env_index, **kwargs):
        return (f"view-{env_index}",), _dense(env_index), None

    monkeypatch.setattr(
        pointcloud_capture,
        "capture_multiview_3d",
        fake_capture,
    )
    output = pointcloud_capture.capture_pointclouds(
        object(),
        (0, 1),
        sensed={},
        num_points=2,
        retain_dense=(1,),
        max_workers=2,
    )

    assert output[0].dense is None
    assert output[0].views == ()
    assert output[1].dense is not None
    assert output[1].views == ("view-1",)


def test_voxel_volume_is_returned(monkeypatch) -> None:
    class Grid:
        def to_dense(self, *, include_rgb):
            assert include_rgb is True
            return np.ones((2, 2, 2, 4), dtype=np.float32)

    monkeypatch.setattr(
        pointcloud_capture,
        "capture_multiview_3d",
        lambda env, *, env_index, **kwargs: (
            (),
            _dense(env_index),
            None,
        ),
    )
    monkeypatch.setattr(
        pointcloud_capture,
        "voxelize_pointcloud",
        lambda *args, **kwargs: Grid(),
    )

    output = pointcloud_capture.capture_pointclouds(
        object(),
        (0,),
        sensed={},
        num_points=None,
        voxel_size_m=0.01,
    )

    assert output[0].points is None
    assert output[0].voxel_volume.shape == (2, 2, 2, 4)


def test_duplicate_or_empty_selection_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        pointcloud_capture.capture_pointclouds(
            object(),
            (0, 0),
            sensed={},
            num_points=1,
        )
    with pytest.raises(ValueError, match="nonnegative"):
        pointcloud_capture.capture_pointclouds(
            object(),
            (-1,),
            sensed={},
            num_points=1,
        )
