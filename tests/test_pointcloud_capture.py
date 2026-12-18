"""Bounded per-environment point-cloud capture."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs import pointcloud_capture
from sensetwin.envs.sensed import capture_multiview_3d
from sensetwin.sensors.geometry.geometry_3d import FusedPointCloud
from sensetwin.sensors.geometry.pointcloud_batch import CloudBatchResult
from sensetwin.sensors.vision.lens import LensModel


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


def test_deferred_capture_fuses_once_in_environment_order(monkeypatch) -> None:
    calls = []

    def fake_capture(env, *, env_index, **kwargs):
        assert kwargs["fuse"] is False
        assert kwargs["compute_voxels"] is False
        return (f"view-{env_index}",), None, None

    def fake_fuse(groups, **kwargs):
        calls.append(groups)
        assert kwargs["backend"] == "reference"
        assert kwargs["num_points"] is None
        assert kwargs["use_fps"] is True
        clouds = tuple(
            _dense(int(group[0].removeprefix("view-"))) for group in groups
        )
        return CloudBatchResult(clouds, None)

    monkeypatch.setattr(
        pointcloud_capture, "capture_multiview_3d", fake_capture,
    )
    monkeypatch.setattr(
        pointcloud_capture, "fuse_pointcloud_batch", fake_fuse,
    )
    output = pointcloud_capture.capture_pointclouds(
        object(), (2, 0, 1), sensed={}, num_points=None,
        retain_dense=(1,), max_workers=3, backend="reference",
    )

    assert calls == [[("view-2",), ("view-0",), ("view-1",)]]
    assert [item.env_index for item in output] == [2, 0, 1]
    assert output[0].views == ()
    assert output[2].views == ("view-1",)
    assert output[2].dense is not None


def test_capture_worker_exception_propagates(monkeypatch) -> None:
    def fake_capture(env, *, env_index, **kwargs):
        if env_index == 1:
            raise RuntimeError("capture failed")
        return (), _dense(env_index), None

    monkeypatch.setattr(
        pointcloud_capture, "capture_multiview_3d", fake_capture,
    )
    with pytest.raises(RuntimeError, match="capture failed"):
        pointcloud_capture.capture_pointclouds(
            object(), (0, 1), sensed={}, num_points=None, max_workers=2,
        )


def test_deferred_capture_requests_device_sampling(monkeypatch) -> None:
    def fake_capture(env, *, env_index, **kwargs):
        return (f"view-{env_index}",), None, None

    def fake_fuse(groups, **kwargs):
        assert kwargs["num_points"] == 3
        assert kwargs["use_fps"] is True
        assert kwargs["include_dense"] is False
        clouds = tuple(_dense(int(group[0].removeprefix("view-")))
                       for group in groups)
        return CloudBatchResult(clouds, None)

    monkeypatch.setattr(pointcloud_capture, "capture_multiview_3d",
                        fake_capture)
    monkeypatch.setattr(pointcloud_capture, "fuse_pointcloud_batch", fake_fuse)
    output = pointcloud_capture.capture_pointclouds(
        object(), (1, 0), sensed={}, num_points=3,
        max_workers=1, backend="reference",
    )

    assert all(item.points.shape == (2, 6) for item in output)
    assert all(item.dense is None for item in output)


def _capture_env(origins):
    lens = LensModel(
        mode="perspective", focal_length=0.01, horizontal_aperture=0.02,
        width=2, height=2,
    )
    mount = SimpleNamespace(name="scene", lens=lens)
    sensors = SimpleNamespace(
        observe=("scene",), resolved_mounts=lambda: (mount,),
    )
    return SimpleNamespace(
        scene=SimpleNamespace(env_origins=origins),
        cfg=SimpleNamespace(sensors=sensors, sim=SimpleNamespace(dt=0.01)),
        sim=SimpleNamespace(get_physics_step_count=lambda: 3),
    )


def _sensed_capture():
    pair = np.ones((1, 2, 2, 2), dtype=np.float32)
    pair[..., 0] = 1.0
    pose = np.array([[10.0, 20.0, 30.0, 0.0, 0.0, 0.0, 1.0]])
    return {
        "camera:scene": {"values": np.zeros((1, 2, 2, 3), dtype=np.uint8)},
        "depth:scene": {"values": pair, "pose": pose},
    }


def test_capture_subtracts_declared_environment_origin() -> None:
    env = _capture_env(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
    views, cloud, voxels = capture_multiview_3d(
        env, sensed=_sensed_capture(), fuse=False,
    )
    assert cloud is None
    assert voxels is None
    np.testing.assert_array_equal(views[0].pose_w[:3], [9.0, 18.0, 27.0])


def test_capture_origin_read_failure_raises() -> None:
    class BrokenOrigins:
        def __getitem__(self, index):
            raise OSError("source unavailable")

    env = _capture_env(BrokenOrigins())
    with pytest.raises(RuntimeError, match=r"env_origins\[0\]") as caught:
        capture_multiview_3d(env, sensed=_sensed_capture(), fuse=False)
    assert isinstance(caught.value.__cause__, OSError)


def test_capture_origin_shape_failure_raises() -> None:
    env = _capture_env(np.zeros((1, 2), dtype=np.float32))
    with pytest.raises(RuntimeError, match="finite XYZ"):
        capture_multiview_3d(env, sensed=_sensed_capture(), fuse=False)
