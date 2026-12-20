"""Current preview patches require complete, consecutive solved evidence."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sensetwin.envs.audio_sensed import audio_source_sensed
from sensetwin.envs.sim2real_bench.audio_preview import PreviewAudio
from sensetwin.envs.sim2real_bench.collector_audio_pbr import MIC
from sensetwin.sensors.audio.audio_sensor import AudioSensor
from tests.envs.test_benchmark_audio_work import _capture, _scene


def _preview(substeps=None):
    env, observer, state, contacts = _scene()
    env.num_envs = 1
    env.cfg.sensors = SimpleNamespace(audio_observe=("mic",))
    env.cfg.sim.dt = 1 / 30
    env.sim.step = 8
    env.sim.get_physics_step_count = lambda: env.sim.step
    env.task.audio_meta = SimpleNamespace(material="ceramic_2", mass_kg=.115)
    env._automatic_contact_recorder = SimpleNamespace(capture_substeps=True)
    sensor = _Sensor()
    sensor.cfg = SimpleNamespace(
        bind="world", pos=MIC, rot=(0, 0, 0, 1), n_mels=64, n_frames=16,
    )
    sensor._num_envs = 1
    sensor._data = SimpleNamespace()
    env.scene = {"audio_mic": sensor}
    if substeps is not None:
        env.cfg.sim.physics.num_substeps = substeps
    env._preview_audio = PreviewAudio(env)
    return env, state, contacts


class _Sensor:
    publish_pressure_features = AudioSensor.publish_pressure_features
    pose_w = AudioSensor.pose_w
    set_pose_w = AudioSensor.set_pose_w
    frames_mel = AudioSensor.frames_mel
    num_instances = 1


def _read(env):
    return audio_source_sensed(env, "mic", {})["values"]


def _with_work():
    env, state, contacts = _preview()
    np.testing.assert_array_equal(_read(env), -8)
    env.sim.step += 1
    _capture(env, state, contacts)
    np.testing.assert_array_equal(_read(env), -8)
    env.sim.step += 1
    state.body_qd[0] = (1, 2, 0, 0, 0, 0)
    contacts.force[0] = (-5, -6, 0, 0, 0, 0)
    return env, state, contacts


def test_work_reaches_current_render_core(monkeypatch):
    from sensetwin.envs.sim2real_bench.audio_preview import _BenchRenderer
    env, state, contacts = _with_work()
    captured = []

    def inspect(renderer, observation):
        captured.append(observation)
        raise RuntimeError("stop before GPU radiation")

    monkeypatch.setattr(_BenchRenderer, "render_stream_window", inspect)
    with pytest.raises(RuntimeError, match="before GPU"):
        _capture(env, state, contacts)
    obs, = captured
    assert obs._stream_core_count == 1600
    assert not obs.power_w_48k[1600:].any()
    assert env.drain_contact_work() == []
    assert obs.power_w_48k.sum() > 0
    with pytest.raises(RuntimeError, match="Missing current"):
        _read(env)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA radiation")
def test_preview_reads_current_work_without_consuming_driver():
    env, state, contacts = _with_work()
    _capture(env, state, contacts)
    patch = _read(env)
    assert patch.max() > -8
    np.testing.assert_array_equal(_read(env), patch)
    assert env.drain_contact_work()[0].friction_work_j > 0


def test_preview_rejects_missing_and_skipped_intervals():
    env, state, contacts = _preview()
    env.sim.step += 1
    with pytest.raises(RuntimeError, match="Missing current"):
        _read(env)
    env.sim.step += 1
    with pytest.raises(RuntimeError, match="consecutive"):
        _capture(env, state, contacts)


def test_preview_rejects_missing_recorder_even_at_reset():
    env, *_ = _preview()
    env._automatic_contact_recorder = None
    with pytest.raises(RuntimeError, match="substep capture"):
        PreviewAudio(env)
