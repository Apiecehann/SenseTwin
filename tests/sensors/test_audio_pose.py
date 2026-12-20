"""Placed-microphone pose resolution, sensor state and driver export."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.audio_pose import (
    AudioPoseError,
    compose_audio_poses,
    resolve_audio_poses,
    validate_audio_pose,
)
from sensetwin.sensors.audio.audio_sensor import (
    AUDIO_FIELDS,
    AudioKind,
    AudioSensor,
    AudioSensorCfg,
)
from sensetwin.sensors.kinds import SensorCfg


class _Scene(dict):
    def __init__(self, assets: dict, origins: np.ndarray, cfg=None):
        super().__init__(assets)
        self.env_origins = origins
        if cfg is not None:
            self.cfg = cfg


def _asset(prim_path, *, position=(0.0, 0.0, 0.0), rot=(1, 0, 0, 0)):
    cfg = SimpleNamespace(
        prim_path=prim_path,
        init_state=SimpleNamespace(pos=position, rot=rot),
    )
    return cfg


def _env(*, root_pose=None, body_pose=None, origins=None):
    robot_cfg = _asset("{ENV_REGEX_NS}/Robot")
    table_cfg = _asset(
        "{ENV_REGEX_NS}/Table", position=(0.5, 0.0, -0.025)
    )
    scene_cfg = SimpleNamespace(robot=robot_cfg, table=table_cfg, num_envs=2)
    data = SimpleNamespace(body_names=["base", "hand"])
    if root_pose is not None:
        data.root_link_pose_w = np.asarray(root_pose, dtype=np.float32)
    if body_pose is not None:
        data.body_link_pose_w = np.asarray(body_pose, dtype=np.float32)
    robot = SimpleNamespace(
        data=data, body_names=["base", "hand"], cfg=robot_cfg)
    table = SimpleNamespace(data=SimpleNamespace(), cfg=table_cfg)
    if origins is None:
        origins = np.zeros((2, 3), dtype=np.float32)
    scene = _Scene({"robot": robot, "table": table}, origins, scene_cfg)
    return SimpleNamespace(
        num_envs=2, scene=scene, cfg=SimpleNamespace(scene=scene_cfg)
    )


def _z_quarter_turn() -> np.ndarray:
    value = np.sqrt(0.5)
    return np.array((0.0, 0.0, value, value), dtype=np.float32)


@pytest.fixture
def make_sensor(monkeypatch):
    base = AudioSensor.__mro__[1]
    monkeypatch.setattr(base, "_register_callbacks", lambda self: None)
    monkeypatch.setattr(base, "_initialize_impl", lambda self: None)

    def make(**kwargs):
        cfg = AudioSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            n_mels=8,
            n_frames=4,
            **kwargs,
        )
        sensor = AudioSensor(cfg)
        sensor._num_envs = 2
        sensor._initialize_impl()
        return sensor

    return make


def test_world_placement_is_static_and_tiled():
    poses = resolve_audio_poses(
        SimpleNamespace(), bind="world", pos=(1, 2, 3),
        rot=(0, 0, 0, 1), num_envs=3,
    )
    np.testing.assert_allclose(
        poses, np.tile((1, 2, 3, 0, 0, 0, 1), (3, 1)), atol=1e-7
    )
    assert validate_audio_pose("")[0] == "world"


def test_root_binding_composes_parent_times_local():
    roots = np.array([
        (1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0),
        (-1.0, 0.5, 0.0, 0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)),
    ], dtype=np.float32)
    poses = resolve_audio_poses(
        _env(root_pose=roots), bind="Robot", pos=(0.2, 0.1, 0.3),
        rot=(0, 0, 0, 1),
    )
    np.testing.assert_allclose(poses[0, :3], (1.2, 2.1, 3.3), atol=1e-6)
    np.testing.assert_allclose(
        poses[1, :3], (-1.1, 0.7, 0.3), atol=1e-6
    )
    np.testing.assert_allclose(poses[1, 3:], _z_quarter_turn(), atol=1e-6)


def test_separate_root_fields_convert_wxyz_to_xyzw():
    env = _env()
    env.scene["robot"].data.root_pos_w = np.array(((1, 2, 3), (4, 5, 6)))
    env.scene["robot"].data.root_quat_w = np.array(
        ((np.sqrt(0.5), 0, 0, np.sqrt(0.5)),
         (0, 0, 0, 1)), dtype=np.float32,
    )
    poses = resolve_audio_poses(env, bind="Robot", pos=(0.1, 0, 0))
    np.testing.assert_allclose(poses[0, :3], (1, 2.1, 3), atol=1e-6)
    np.testing.assert_allclose(poses[0, 3:], _z_quarter_turn(), atol=1e-6)


def test_body_link_binding_uses_live_body_pose():
    bodies = np.array([
        [(0, 0, 0, 0, 0, 0, 1), (0.4, 0.1, 0.2, 0, 0, 0, 1)],
        [(1, 0, 0, 0, 0, 0, 1), (1.3, -0.2, 0.4, 0, 0, 0, 1)],
    ], dtype=np.float32)
    poses = resolve_audio_poses(
        _env(body_pose=bodies), bind="Robot/hand", pos=(0.0, 0.0, 0.05)
    )
    np.testing.assert_allclose(poses[:, :3], ((0.4, 0.1, 0.25),
                                              (1.3, -0.2, 0.45)), atol=1e-6)


def test_body_binding_can_use_find_bodies_indices():
    bodies = np.array([
        [(0, 0, 0, 0, 0, 0, 1), (0.4, 0.1, 0.2, 0, 0, 0, 1)],
        [(1, 0, 0, 0, 0, 0, 1), (1.3, -0.2, 0.4, 0, 0, 0, 1)],
    ], dtype=np.float32)
    env = _env(body_pose=bodies)
    robot = env.scene["robot"]
    del robot.body_names
    del robot.data.body_names
    robot.find_bodies = lambda names, preserve_order=True: ([1], ["hand"])
    poses = resolve_audio_poses(env, bind="Robot/hand")
    np.testing.assert_allclose(poses[1, :3], (1.3, -0.2, 0.4), atol=1e-6)


def test_quaternion_composition_is_parent_times_local():
    parent = np.array([[0, 0, 0, 0, 0, np.sqrt(0.5), np.sqrt(0.5)]])
    local = np.array([[0, 0, 0, np.sqrt(0.5), 0, 0, np.sqrt(0.5)]])
    result = compose_audio_poses(parent, local)
    expected = (0.5, 0.5, 0.5, 0.5)
    np.testing.assert_allclose(result[0, 3:], expected, atol=1e-6)


def test_config_fallback_uses_wxyz_and_environment_origins():
    env = _env(origins=np.array(((2, 0, 0), (0, 3, 0)), dtype=np.float32))
    env.cfg.scene.table.init_state.rot = (np.sqrt(0.5), 0, 0, np.sqrt(0.5))
    poses = resolve_audio_poses(
        env, bind="Table", pos=(0.1, 0.0, 0.0), rot=(0, 0, 0, 1)
    )
    np.testing.assert_allclose(poses[0, :3], (2.5, 0.1, -0.025), atol=1e-6)
    np.testing.assert_allclose(poses[0, 3:], (0, 0, np.sqrt(0.5), np.sqrt(0.5)))


def test_multiple_microphones_keep_independent_poses(make_sensor):
    first = make_sensor(name="left", pos=(0.1, 0, 0))
    second = make_sensor(name="right", pos=(-0.1, 0, 0))
    np.testing.assert_allclose(first.pose_w()[0, :3], (0.1, 0, 0))
    np.testing.assert_allclose(second.pose_w()[0, :3], (-0.1, 0, 0))
    entry = SensorCfg(name="mic", kind="audio", bind="Robot",
                      microphone_model="empirical_reference", pos=(1, 2, 3))
    built = AudioKind().build(entry)
    assert built.pos == (1.0, 2.0, 3.0)
    assert {"bind", "pos", "rot"} <= set(AUDIO_FIELDS)


@pytest.mark.parametrize(
    "statement",
    [
        {"pos": (0, 0)},
        {"pos": (0, np.nan, 0)},
        {"rot": (0, 0, 0, 0)},
        {"rot": (0, 0, 0, 2)},
        {"bind": "../Robot"},
        {"bind": "/World/Robot"},
    ],
)
def test_invalid_placements_are_rejected(statement):
    with pytest.raises(AudioPoseError):
        validate_audio_pose(**statement)


def test_invalid_runtime_pose_and_unresolved_attachment_error(
    make_sensor, tmp_path
):
    attached = make_sensor(bind="Robot")
    with pytest.raises(RuntimeError, match="no resolved runtime pose"):
        attached.pose_w()
    with pytest.raises(RuntimeError, match="no resolved runtime pose"):
        attached.ingest(0.0, 1.0)
    with pytest.raises(RuntimeError, match="no resolved runtime pose"):
        attached.save_contact_driver(tmp_path / "unresolved.npz")
    with pytest.raises(AudioPoseError):
        attached.set_pose_w(np.zeros((2, 6)))
    with pytest.raises(AudioPoseError):
        attached.set_pose_w(np.full((2, 7), np.nan))


def test_driver_round_trip_preserves_old_fields_and_adds_microphone(
    make_sensor, tmp_path
):
    sensor = make_sensor(
        name="bench", bind="Robot", pos=(0.2, 0.1, 0.3),
        rot=(0, 0, 0, 1),
    )
    sensor.set_pose_w(np.array([
        (1, 2, 3, 0, 0, 0, 1),
        (4, 5, 6, 0, 0, 0, 1),
    ], dtype=np.float32))
    sensor.set_trace_intent()
    sensor.ingest(1.0, 2.0, 0.5, 0.25)
    sensor.set_pose_w(np.array([
        (1.1, 2, 3, 0, 0, 0, 1),
        (4.1, 5, 6, 0, 0, 0, 1),
    ], dtype=np.float32))
    sensor.ingest(1.1, 1.0, 0.4, 0.2)
    path = sensor.save_contact_driver(tmp_path / "driver.npz", env=1)
    with np.load(path, allow_pickle=False) as data:
        assert data["mic_id"].item() == "bench"
        assert data["mic_bind"].item() == "Robot"
        np.testing.assert_allclose(data["times"], (0, 0.1))
        np.testing.assert_allclose(data["force_n"], (2, 1))
        np.testing.assert_allclose(data["speed_m_s"], (0.5, 0.4))
        np.testing.assert_allclose(data["fill_fraction"], (0.25, 0.2))
        np.testing.assert_allclose(data["mic_local_pose"], (0.2, 0.1, 0.3,
                                                            0, 0, 0, 1))
        np.testing.assert_allclose(data["mic_pose"], ((4, 5, 6, 0, 0, 0, 1),
                                                      (4.1, 5, 6, 0, 0, 0, 1)))
        assert {"activity", "impulse_times", "impulse_energy_j",
                "duration_s", "audio_meta_json"} <= set(data.files)


def test_reset_clears_pose_trace_but_keeps_resolved_pose(make_sensor):
    sensor = make_sensor()
    sensor.set_trace_intent()
    sensor.ingest(0.0, 1.0)
    sensor.reset_traces(np.array([True, False]))
    assert sensor._traces[0]["mic_pose"] == []
    assert len(sensor._traces[1]["times"]) == 1
    np.testing.assert_allclose(sensor.pose_w()[0], (0, 0, 0, 0, 0, 0, 1))
