"""Legacy/device excitation parity and lane-validity regressions."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sensetwin.sensors.audio.audio_sensor import (  # noqa: E402
    AudioSensor,
    AudioSensorCfg,
)
from sensetwin.sim.audio.source import AudioSourceSimulator  # noqa: E402


@pytest.fixture
def make_sensor(monkeypatch):
    base = AudioSensor.__mro__[1]
    monkeypatch.setattr(base, "_register_callbacks", lambda self: None)
    monkeypatch.setattr(base, "_initialize_impl", lambda self: None)

    def make(count=2, **kwargs):
        cfg = AudioSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            n_mels=4,
            n_frames=3,
            **kwargs,
        )
        sensor = AudioSensor(cfg)
        sensor._num_envs = count
        sensor._device = "cpu"
        sensor._data_dirty = False
        sensor._initialize_impl()
        return sensor

    return make


def test_invalid_lane_freezes_history_and_publishes_zero_frame(make_sensor):
    sensor = make_sensor()
    sensor.set_trace_intent()
    sensor.ingest(0.0, np.array([1.0, 2.0]), np.array([0.5, 0.5]))
    ring = sensor._mel_ring.copy()
    energy = sensor._energy_env.copy()
    previous = sensor._prev_force.copy()
    sensor.ingest(
        0.1, np.array([9.0, 9.0]), np.array([9.0, 9.0]),
        env_mask=np.array([False, True]),
    )
    assert sensor.valid_mask.tolist() == [False, True]
    np.testing.assert_array_equal(sensor.data.force_n[0], 0.0)
    np.testing.assert_array_equal(sensor.data.speed_m_s[0], 0.0)
    np.testing.assert_array_equal(sensor.data.impulse_j[0], 0.0)
    np.testing.assert_array_equal(sensor.data.activity[0], 0.0)
    np.testing.assert_array_equal(sensor._mel_ring[0], ring[0])
    np.testing.assert_array_equal(sensor._energy_env[0], energy[0])
    np.testing.assert_array_equal(sensor._prev_force[0], previous[0])
    assert not np.array_equal(sensor._mel_ring[1], ring[1])
    assert [len(trace["times"]) for trace in sensor._traces] == [1, 2]


@pytest.mark.parametrize("time_s", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_time_does_not_write_clock_or_state(make_sensor, time_s):
    sensor = make_sensor()
    sensor.set_trace_intent()
    sensor.ingest(0.2, np.array([1.0, 2.0]), np.array([0.5, 0.5]))
    ring = sensor._mel_ring.copy()
    energy = sensor._energy_env.copy()
    previous = sensor._prev_force.copy()
    sensor.ingest(time_s, np.array([9.0, 9.0]), np.array([9.0, 9.0]))
    assert sensor._prev_time == 0.2
    assert not sensor.valid_mask.any()
    np.testing.assert_array_equal(sensor._mel_ring, ring)
    np.testing.assert_array_equal(sensor._energy_env, energy)
    np.testing.assert_array_equal(sensor._prev_force, previous)
    np.testing.assert_array_equal(sensor.data.force_n, 0.0)
    assert [len(trace["times"]) for trace in sensor._traces] == [1, 1]


def test_nonfinite_force_and_speed_are_sanitized_but_valid(make_sensor):
    sensor = make_sensor(count=3)
    sensor.ingest(
        0.0,
        np.array([np.nan, np.inf, -np.inf]),
        np.array([np.nan, np.inf, -np.inf]),
    )
    assert sensor.valid_mask.tolist() == [True, True, True]
    np.testing.assert_array_equal(sensor.data.force_n, 0.0)
    np.testing.assert_array_equal(sensor.data.speed_m_s, 0.0)
    with pytest.raises(RuntimeError, match="PBR"):
        sensor.frames_mel()


def test_nonfinite_pose_lane_is_invalid_without_host_clock_change(
    make_sensor, monkeypatch
):
    sensor = make_sensor()
    sensor.ingest(0.0, 1.0, 0.5)
    ring = sensor._mel_ring.copy()
    pose = sensor.pose_w()
    pose[0, 0] = np.nan
    monkeypatch.setattr(sensor, "pose_w", lambda: pose)
    sensor.ingest(0.1, 2.0, 0.5)
    assert sensor.valid_mask.tolist() == [False, True]
    assert sensor._prev_time == 0.1
    np.testing.assert_array_equal(sensor._mel_ring[0], ring[0])


@pytest.mark.parametrize(
    "material,threshold", [("wood_2", 0.9), ("metal_2", 0.2)]
)
def test_custom_sensor_config_matches_device_source(
    make_sensor, material, threshold
):
    sensor = make_sensor(
        audio_material=material, impulse_force_threshold_n=threshold
    )
    source = AudioSourceSimulator(
        2, n_mels=4, material=material, device="cpu",
        impulse_force_threshold_n=threshold,
    )
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 2)
    forces = ([1.0, 3.0], [1.2, 2.0], [4.0, 0.5])
    speeds = ([0.2, 0.4], [0.3, 0.1], [0.6, 0.2])
    for step, (force, speed) in enumerate(zip(forces, speeds)):
        frame = source.update(
            torch.tensor(force), torch.tensor(speed), 1 / 30, pose, step
        )
        actual = sensor.ingest_device(frame)
        expected = sensor.ingest(step / 30, force, speed)
        torch.testing.assert_close(
            actual[..., 0], torch.as_tensor(expected),
            rtol=3.0e-5, atol=3.0e-6,
        )
