"""Fake-based tests for the explicit environment device-audio integration."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sensetwin.envs.audio_source import (  # noqa: E402
    audio_source_group,
    reset_audio_source,
    start_audio_source,
)
from sensetwin.envs.cfg_sensors import SensorsCfg  # noqa: E402
from sensetwin.envs.env import ManagerTaskEnv  # noqa: E402
from sensetwin.envs.sensed import read_sensed  # noqa: E402
from sensetwin.sensors.audio.audio_sensor import (  # noqa: E402
    AudioSensor,
    AudioSensorCfg,
)
from sensetwin.sensors.audio.pose_device import (  # noqa: E402
    resolve_audio_poses_device,
)
from sensetwin.sim.audio import AudioSourceCfg  # noqa: E402
from sensetwin.sim.backends import ManagerBasedRLEnvWarp  # noqa: E402


class _ConcreteEnv(ManagerTaskEnv):
    def success_check(self, state):
        return None


class _Scene(dict):
    num_envs = 2


def _sensor(monkeypatch):
    base = AudioSensor.__mro__[1]
    monkeypatch.setattr(base, "_register_callbacks", lambda self: None)
    monkeypatch.setattr(base, "_initialize_impl", lambda self: None)
    cfg = AudioSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        name="mic",
        bind="Fixture",
        n_mels=4,
        n_frames=3,
    )
    sensor = AudioSensor(cfg)
    sensor._num_envs = 2
    sensor._device = "cpu"
    sensor._initialize_impl()
    return sensor


def _env(monkeypatch):
    sensor = _sensor(monkeypatch)
    pose = torch.tensor(
        [[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]] * 2,
        dtype=torch.float32,
    )
    fixture = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="{ENV_REGEX_NS}/Fixture"),
        data=SimpleNamespace(root_link_pose_w=pose),
    )
    contact = SimpleNamespace(
        data=SimpleNamespace(net_forces_w=torch.tensor(
            [[[3.0, 4.0, 0.0]], [[0.0, 1.0, 0.0]]]
        ))
    )
    robot = SimpleNamespace(data=SimpleNamespace(
        body_link_lin_vel_w=torch.tensor(
            [[[0.0, 3.0, 4.0]], [[0.0, 0.0, 2.0]]]
        )
    ))
    sensors = SimpleNamespace(
        audio_observe=("mic",),
        audio_source=AudioSourceCfg(sensor="mic", device="cpu"),
        modalities=("rgb",),
        observe=(),
        tactile_observe=(),
        record_samples=True,
        resolved_mounts=lambda: (),
    )
    return SimpleNamespace(
        cfg=SimpleNamespace(
            sensors=sensors, sim=SimpleNamespace(dt=0.02), decimation=2
        ),
        scene=_Scene(audio_mic=sensor, Fixture=fixture,
                     contact=contact, robot=robot),
        sim=SimpleNamespace(get_physics_step_count=lambda: 0),
        num_envs=2,
        device="cpu",
        spec=SimpleNamespace(observations=SimpleNamespace(groups=(
            SimpleNamespace(name="audio", terms=("mic",)),
        ))),
        _audio_source_runtime=None,
        _audio_source_adapter=None,
        _automatic_contact_runtime=None,
    )


def test_source_opt_in_is_disabled_by_default():
    assert SensorsCfg().audio_source is None


def test_disabled_env_step_does_not_construct_or_prepare_audio(monkeypatch):
    cfg = SimpleNamespace(
        sensors=SimpleNamespace(
            automatic_contacts=None, audio_source=None,
            isp_requested=lambda: False,
        ),
        sim=SimpleNamespace(dt=0.02), decimation=2,
    )

    def initialize(env, cfg, render_mode=None, **kwargs):
        env.cfg = cfg

    monkeypatch.setattr(ManagerBasedRLEnvWarp, "__init__", initialize)
    monkeypatch.setattr(
        ManagerTaskEnv, "_validate_spec_against_runtime", lambda self: None
    )
    monkeypatch.setattr(
        "sensetwin.sim.preflight.preflight_launch",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        "sensetwin.sim.upstream.register_warp_roots", lambda *args: None
    )
    env = _ConcreteEnv(cfg)
    assert env._audio_source_runtime is None
    events = []
    monkeypatch.setattr(
        ManagerBasedRLEnvWarp, "step",
        lambda self, action: events.append("step"),
    )
    env.step(torch.zeros(1))
    assert events == ["step"]


def test_consumers_and_step_share_pre_step_frame_then_advance(monkeypatch):
    from sensetwin.envs import sensed

    fake = _env(monkeypatch)
    env = _ConcreteEnv.__new__(_ConcreteEnv)
    env.__dict__.update(fake.__dict__)
    step_count = [0]
    env.sim = SimpleNamespace(get_physics_step_count=lambda: step_count[0])
    start_audio_source(env, env.cfg.sensors.audio_source)
    runtime = env._audio_source_runtime
    samples = []
    original = runtime.sensor.ingest_device

    def sample(frame):
        samples.append(frame.step_id)
        return original(frame)

    monkeypatch.setattr(runtime.sensor, "ingest_device", sample)
    monkeypatch.setattr(
        sensed, "_contact_force_per_env",
        lambda env: pytest.fail("legacy host force read"),
    )
    monkeypatch.setattr(
        sensed, "_ee_speed_per_env",
        lambda env: pytest.fail("legacy host speed read"),
    )
    policy_before = env.sensed_group("audio")
    recorded_before = read_sensed(env, {
        "audio:mic": {"modality": "audio_mel", "source": "mic"}
    })
    assert samples == [0]
    np.testing.assert_array_equal(
        recorded_before["audio:mic"]["values"], policy_before[:, 0]
    )

    def physics_step(self, action):
        env.scene["contact"].data.net_forces_w.fill_(99.0)
        env.scene["robot"].data.body_link_lin_vel_w.fill_(88.0)
        env.scene["Fixture"].data.root_link_pose_w[:, 0] = 9.0
        step_count[0] += 1
        return "result"

    monkeypatch.setattr(ManagerBasedRLEnvWarp, "step", physics_step)
    assert env.step(torch.zeros(1)) == "result"
    assert samples == [0]
    frame = runtime.source.frame
    assert frame.step_id == 0
    assert frame.force.tolist() == [5.0, 1.0]
    assert frame.speed.tolist() == [5.0, 2.0]
    assert frame.pose[0, :3].tolist() == [1.0, 2.0, 3.0]
    env.sensed_group("audio")
    assert samples == [0, 1]
    assert frame.step_id == 1
    assert frame.force[0].item() == pytest.approx(99.0 * 3.0 ** 0.5)
    assert frame.speed[0].item() == pytest.approx(88.0 * 3.0 ** 0.5)
    assert frame.pose[0, 0].item() == 9.0


def test_recording_reuses_view_without_legacy_force_reads(monkeypatch):
    from sensetwin.envs import sensed

    env = _env(monkeypatch)
    start_audio_source(env, env.cfg.sensors.audio_source)
    runtime = env._audio_source_runtime
    env.sim = SimpleNamespace(get_physics_step_count=lambda: 2)
    runtime.prepare(2)
    expected = runtime.view().clone()
    samples = []
    original = runtime.sensor.ingest_device

    def sample(frame):
        samples.append(frame.step_id)
        return original(frame)

    monkeypatch.setattr(runtime.sensor, "ingest_device", sample)
    monkeypatch.setattr(
        sensed, "_contact_force_per_env",
        lambda env: pytest.fail("legacy host force read"),
    )
    monkeypatch.setattr(
        sensed, "_ee_speed_per_env",
        lambda env: pytest.fail("legacy host speed read"),
    )
    result = read_sensed(env, {
        "audio:mic": {"modality": "audio_mel", "source": "mic"}
    })
    np.testing.assert_array_equal(result["audio:mic"]["values"], expected)
    assert samples == []


def test_online_acquisition_and_sampling_avoid_host_reads(monkeypatch):
    env = _env(monkeypatch)
    start_audio_source(env, env.cfg.sensors.audio_source)

    def forbidden(*args, **kwargs):
        pytest.fail("online audio read the host")

    with monkeypatch.context() as patch:
        for name in ("cpu", "numpy", "item"):
            patch.setattr(torch.Tensor, name, forbidden)
        pose = resolve_audio_poses_device(
            env, bind="Fixture", device="cpu"
        )
        group = audio_source_group(env, "audio")
    assert pose.shape == (2, 7)
    assert pose[0, :3].tolist() == [1.0, 2.0, 3.0]
    assert group.shape == (2, 1, 4, 3, 1)


def test_recording_d2h_is_isolated_from_policy(monkeypatch):
    env = _env(monkeypatch)
    start_audio_source(env, env.cfg.sensors.audio_source)
    runtime = env._audio_source_runtime
    audio_source_group(env, "audio")
    pointer = runtime.view().untyped_storage().data_ptr()
    original = torch.Tensor.cpu
    reads = []

    def counted(tensor, *args, **kwargs):
        if tensor.untyped_storage().data_ptr() == pointer:
            reads.append(tensor.device)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", counted)
    audio_source_group(env, "audio")
    assert reads == []
    read_sensed(env, {
        "audio:mic": {"modality": "audio_mel", "source": "mic"}
    })
    assert reads == [torch.device("cpu")]


def test_environment_reset_invalidates_selected_lanes(monkeypatch):
    env = _env(monkeypatch)
    start_audio_source(env, env.cfg.sensors.audio_source)
    runtime = env._audio_source_runtime
    runtime.prepare(0)
    retained = runtime.view()[1, :, :, 0].clone()
    ids = torch.tensor([0])
    reset_audio_source(env, ids)
    assert runtime.key is None
    assert runtime.source.generation == 1
    assert runtime.sensor._device_sampler.generation == 1
    assert torch.count_nonzero(runtime.sensor._device_sampler.ring[0] + 8) == 0
    assert torch.equal(runtime.sensor._device_sampler.ring[1], retained)
    audio_source_group(env, "audio")
    assert runtime.key == (0, 1)


def test_opt_in_refuses_ambiguous_multi_sensor_routing(monkeypatch):
    env = _env(monkeypatch)
    env.cfg.sensors.audio_observe = ("mic", "other")
    with pytest.raises(ValueError, match="exactly one"):
        start_audio_source(env, env.cfg.sensors.audio_source)
