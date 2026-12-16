"""Fast collection omits clouds while retaining other sensor products."""

from __future__ import annotations

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from scripts import collect_artifacts
from scripts.collect_args import build_parser
from scripts.collect_capture import _Capture
from scripts.collect_geometry import export_geometry
from scripts.collect_wave import CollectWave, CollectionSession
from sensetwin.envs import pointcloud_capture
from sensetwin.learning.export.episode import (
    ArmSpec,
    Episode,
    RobotSpec,
)


def _wave() -> CollectWave:
    specs = {
        "camera:scene": {
            "source": "scene",
            "modality": "rgb",
            "storage": "frame",
            "shape": [2, 2, 3],
            "dtype": "uint8",
        },
        "tactile:pad_left": {
            "source": "pad_left",
            "modality": "tactile_rgb",
            "storage": "frame",
            "shape": [2, 2, 3],
            "dtype": "uint8",
        },
        "depth:scene": {
            "source": "scene",
            "modality": "depth",
            "storage": "scalar",
            "shape": [2, 2],
            "dtype": "float32",
        },
        "audio:mic": {
            "source": "mic",
            "modality": "audio_mel",
            "storage": "scalar",
            "shape": [2, 2, 1],
            "dtype": "float32",
        },
    }
    session = CollectionSession(
        args=SimpleNamespace(
            no_pointcloud=True,
            skip_depth_h5=False,
            export_dense_voxel_h5=True,
            fps_points=4,
            voxel_size_mm=10.0,
            depth_profile="clean",
        ),
        env=SimpleNamespace(),
        cfg=SimpleNamespace(
            sensors=SimpleNamespace(observe=("scene",)),
        ),
        specs=specs,
        ep_recorder=SimpleNamespace(),
        controller=SimpleNamespace(),
        trial_plan=SimpleNamespace(),
        num_envs=1,
        target_eps=1,
        started_at=0.0,
    )
    return CollectWave(session, ((0, 0),), 0)


def _capture(wave: CollectWave) -> _Capture:
    sensed = {}
    for key, spec in wave.session.specs.items():
        shape = (1, *spec["shape"])
        sensed[key] = {
            "values": np.zeros(shape, dtype=spec["dtype"]),
            "timing": np.zeros((1, 4), dtype=np.float64),
            "pose": np.zeros((1, 7), dtype=np.float32),
        }
    return _Capture(
        sensed=sensed,
        forces=np.zeros((1, 6), dtype=np.float32),
        forces_n=np.zeros(1, dtype=np.float32),
        now=0.0,
    )


def test_parser_supports_no_pointcloud() -> None:
    parser = build_parser()

    assert parser.parse_args([]).no_pointcloud is False
    assert parser.parse_args(["--no-pointcloud"]).no_pointcloud is True


def test_no_pointcloud_skips_capture_and_keeps_other_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wave = _wave()
    capture = _capture(wave)
    monkeypatch.setattr(
        pointcloud_capture,
        "capture_pointclouds",
        lambda *_args, **_kwargs: pytest.fail("cloud capture ran"),
    )

    wave._buffer_sensors(capture)
    wave._capture_clouds(capture, 0)

    assert wave.fps_pc_buf == [[]]
    assert wave.fps_pc_t == [[]]
    assert wave.fps_pc_p == [[]]
    assert wave.vox_buf == [[]]
    assert wave.dense_vox_shape is None
    assert len(wave.cam_buf[0]["scene"]) == 1
    assert len(wave.cam_buf[0]["pad_left"]) == 1
    assert len(wave.sensed_buf[0]["depth:scene"]["values"]) == 1
    assert len(wave.sensed_buf[0]["audio:mic"]["values"]) == 1
    assert len(wave.force_buf[0]) == 1


def test_pointcloud_capture_still_runs_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wave = _wave()
    wave.session.args.no_pointcloud = False
    wave.wave_index = 1
    captured = {}

    def capture_clouds(_env, active, **kwargs):
        captured["active"] = active
        captured.update(kwargs)
        points = np.zeros((4, 6), dtype=np.float32)
        return [SimpleNamespace(
            env_index=0,
            points=points,
            voxel_volume=None,
        )]

    monkeypatch.setattr(
        pointcloud_capture,
        "capture_pointclouds",
        capture_clouds,
    )
    monkeypatch.setattr(
        wave,
        "_env_origin_pose",
        lambda _env: np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32),
    )
    capture = _capture(wave)
    wave._buffer_sensors(capture)

    wave._capture_clouds(capture, 0)

    assert captured["active"] == [0]
    assert captured["num_points"] == 4
    assert captured["voxel_size_m"] == 0.01
    assert captured["retain_dense"] == (0,)
    assert len(wave.fps_pc_buf[0]) == 1
    assert "pointcloud_fused:workspace" in wave._series_map(0, 1)


def test_dataset_omits_cloud_series_and_keeps_other_sensors(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wave = _wave()
    wave._buffer_sensors(_capture(wave))
    sensed = wave._series_map(0, 1)
    expected = {
        "depth:scene",
        "audio:mic",
        "tactile:pad_left",
        "force:jaw_6d",
    }
    assert set(sensed) == expected
    episode = _episode(wave, sensed)
    session = SimpleNamespace(
        collected_episodes=[episode],
        ep_video_records=[{"scene": episode.video["scene"]}],
        ep_sensed_records=[sensed],
    )
    setup = _export_setup(wave, tmp_path)
    monkeypatch.setattr(
        collect_artifacts,
        "sensor_config_snapshot",
        lambda _sensors: {},
    )

    path, zarr_path = collect_artifacts.export_dataset(setup, session)

    assert zarr_path == ""
    with h5py.File(path, "r") as handle:
        group = handle["episode_0000"]
        assert set(group["observation.sensors"]) == expected
        assert "observation.images.scene" in group


def _episode(
    wave: CollectWave,
    sensed: dict,
) -> Episode:
    joints = np.zeros((1, 1), dtype=np.float32)
    gripper = np.zeros((1, 0), dtype=np.float32)
    video = {
        "scene": np.stack(wave.cam_buf[0]["scene"], axis=0),
    }
    return Episode(
        index=0,
        arm_count=1,
        state_joint=joints,
        state_gripper=gripper,
        action_joint=joints,
        action_gripper=gripper,
        video=video,
        sensed=sensed,
    )


def _export_setup(wave: CollectWave, tmp_path) -> SimpleNamespace:
    robot = RobotSpec(
        name="test_robot",
        arms=(ArmSpec(name="arm", joint_names=("joint",)),),
    )
    return SimpleNamespace(
        args=SimpleNamespace(
            task="test-task",
            scenery="test-scenery",
            robot=robot.name,
            renderer="test-renderer",
            no_zarr=True,
            hdf5_compression="lzf",
        ),
        cfg=wave.session.cfg,
        spec_hash="test-hash",
        state_groups=("policy",),
        ep_recorder=SimpleNamespace(robot=robot),
        paths=SimpleNamespace(dataset=tmp_path),
    )


def test_geometry_export_is_empty_without_cloud_snapshot() -> None:
    session = SimpleNamespace(best_3d_snap=None)

    assert export_geometry(SimpleNamespace(), session) == {}
