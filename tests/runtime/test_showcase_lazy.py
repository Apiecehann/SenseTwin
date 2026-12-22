"""Showcase voxel grids are derived only for best or video frames."""

from types import SimpleNamespace

import numpy as np
import pytest

import sensetwin.sensors.geometry.geometry_3d as geometry
from sensetwin.envs.pointcloud_capture import (
    PointCloudCapture,
    _finish_batch,
)
from scripts.collect_showcase import ShowcaseMixin


def test_showcase_skips_voxelization_until_needed(monkeypatch) -> None:
    calls = []
    rendered = []
    monkeypatch.setattr(
        geometry,
        "voxelize_pointcloud",
        lambda cloud, **kwargs: calls.append(cloud) or object(),
    )
    monkeypatch.setattr(
        geometry,
        "render_realsense_3d_showcase",
        lambda views, dense, voxel, **kwargs: rendered.append(step)
        or np.zeros((1, 1, 3), np.uint8),
    )
    mixin = object.__new__(ShowcaseMixin)
    mixin.session = SimpleNamespace(
        args=SimpleNamespace(
            no_audio=True, no_tactile=True, max_steps=300,
            video_3d_stride=2, save_3d_video=True, voxel_size_mm=10.0,
        ),
        ep0_scene_frames=[], ep0_time_trace=[], ep0_force_trace=[],
        best_tactile_snap=None, best_3d_snap=None, ep0_3d_frames=[],
    )
    mixin._showcase_tactile = lambda capture, step: None
    capture = SimpleNamespace(
        sensed={"camera:scene": {"values": np.zeros((1, 1, 1, 3))}},
        now=0.1, forces_n=np.array([1.0]),
    )
    item = SimpleNamespace(
        dense=object(), views=(object(),), voxel=None
    )

    for step in (1, 2, 3, 4):
        mixin._showcase(item, capture, step, geometry.voxelize_pointcloud)

    assert len(calls) == 3
    assert rendered == [2, 4]
    assert mixin.session.best_3d_snap[3] == 1


def test_showcase_reuses_exported_voxel(monkeypatch) -> None:
    def unexpected(*args, **kwargs):
        raise AssertionError("an exported voxel must be reused")

    monkeypatch.setattr(geometry, "voxelize_pointcloud", unexpected)
    mixin = object.__new__(ShowcaseMixin)
    mixin.session = SimpleNamespace(
        args=SimpleNamespace(
            no_audio=True, no_tactile=True, max_steps=300,
            video_3d_stride=2, save_3d_video=False, voxel_size_mm=10.0,
        ),
        ep0_scene_frames=[], ep0_time_trace=[], ep0_force_trace=[],
        best_tactile_snap=None, best_3d_snap=None, ep0_3d_frames=[],
    )
    mixin._showcase_tactile = lambda capture, step: None
    capture = SimpleNamespace(
        sensed={"camera:scene": {"values": np.zeros((1, 1, 1, 3))}},
        now=0.1, forces_n=np.array([1.0]),
    )
    voxel = object()
    item = SimpleNamespace(
        dense=object(), views=(object(),), voxel=voxel
    )

    mixin._showcase(item, capture, 1, unexpected)

    assert mixin.session.best_3d_snap[2] is voxel


def test_retained_dense_cloud_has_no_voxel_without_export() -> None:
    dense = object()
    item = PointCloudCapture(
        env_index=0, points=None, views=(object(),), dense=dense,
        retain_dense=True,
    )

    result = _finish_batch(
        [item],
        None,
        None,
        geometry.DEFAULT_WORKSPACE_BOUNDS,
        voxel_leaf_m=0.0035,
    )

    assert result[0].dense is dense
    assert result[0].voxel is None
    assert result[0].voxel_volume is None


def test_showcase_declared_microphone_missing_from_capture_fails() -> None:
    mixin = object.__new__(ShowcaseMixin)
    mixin.session = SimpleNamespace(
        args=SimpleNamespace(no_audio=False),
        cfg=SimpleNamespace(
            sensors=SimpleNamespace(audio_observe=("mic",))
        ),
        ep0_scene_frames=[], ep0_time_trace=[], ep0_force_trace=[],
        ep0_mel_cols=[],
    )
    capture = SimpleNamespace(
        sensed={"camera:scene": {"values": np.zeros((1, 1, 1, 3))}},
        now=0.1, forces_n=np.array([1.0]),
    )

    with pytest.raises(RuntimeError, match="audio:mic"):
        mixin._showcase_common(capture)


def test_showcase_no_audio_explicitly_allows_missing_microphone() -> None:
    mixin = object.__new__(ShowcaseMixin)
    mixin.session = SimpleNamespace(
        args=SimpleNamespace(no_audio=True),
        cfg=SimpleNamespace(
            sensors=SimpleNamespace(audio_observe=("mic",))
        ),
        ep0_scene_frames=[], ep0_time_trace=[], ep0_force_trace=[],
        ep0_mel_cols=[],
    )
    capture = SimpleNamespace(
        sensed={"camera:scene": {"values": np.zeros((1, 1, 1, 3))}},
        now=0.1, forces_n=np.array([1.0]),
    )

    mixin._showcase_common(capture)

    assert mixin.session.ep0_mel_cols == []
