"""CPU regressions for audio hot-path storage and driver compatibility."""

from __future__ import annotations


import numpy as np
import pytest

import sensetwin.sensors.audio.audio_sensor as audio_module
from sensetwin.sensors.audio.audio_sensor import AudioSensor, AudioSensorCfg
from sensetwin.sensors.audio.contact_trace import ContactTrace


@pytest.fixture
def sensor_factory(monkeypatch):
    base = AudioSensor.__mro__[1]

    def base_init(self, cfg):
        self.cfg = cfg
        self._num_envs = 2
        self._initialize_handle = None
        self._invalidate_initialize_handle = None
        self._prim_deletion_handle = None
        self._data_dirty = False

    monkeypatch.setattr(base, "__init__", base_init)
    monkeypatch.setattr(base, "_initialize_impl", lambda self: None)

    def make(**kwargs):
        cfg = AudioSensorCfg(
            prim_path="/World/envs/.*/mic", **kwargs
        )
        sensor = AudioSensor(cfg)
        sensor._initialize_impl()
        sensor.set_trace_intent()
        return sensor

    return make


def _contact(step):
    force = np.array(
        [0.0 if step % 7 == 0 else 1.0 + step * 0.02, 0.3],
        dtype=np.float32,
    )
    speed = np.array([0.0 if step % 5 == 0 else 0.4, 0.02], dtype=np.float32)
    return force, speed, np.array([step / 40.0, 0.5], dtype=np.float32)


def _legacy_step(state, sensor, time_s, force, speed, fill):
    dt = float(np.clip(time_s - state["time"], 1e-4, 0.25))
    state["time"] = time_s
    delta = np.maximum(0.0, force - state["force"])
    mask = delta > sensor.cfg.impulse_force_threshold_n
    impulse = np.where(
        mask,
        np.clip(0.0025 * delta * (0.12 + speed), 1e-4, 0.5),
        0.0,
    ).astype(np.float32)
    activity = np.where(
        (force > 0.25) & (speed > 0.015),
        np.clip((force * speed) / 1.5, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    spectrum, decay = sensor._material_spectrum, sensor._decay
    state["ring"][:, :, :-1] = state["ring"][:, :, 1:]
    for index in range(len(force)):
        energy = state["energy"]
        driven = (
            float(energy[index]) * np.exp(-decay * dt)
            + impulse[index] * np.float32(28.0)
            + activity[index] * np.float32(0.45)
        )
        energy[index] = driven
        friction = np.linspace(
            0.2, 1.0, sensor.cfg.n_mels, dtype=np.float32
        ) * float(activity[index]) * 0.35
        linear = np.maximum(1e-8, driven * spectrum + friction)
        state["ring"][index, :, -1] = np.clip(
            np.log10(linear) * 2.0, -8.0, 0.0
        )
    state["force"] = force.copy()
    return state["ring"].copy(), impulse, activity


@pytest.mark.parametrize("n_frames", [1, 3, 16])
def test_online_outputs_match_legacy_reference(
    sensor_factory, n_frames
) -> None:
    sensor = sensor_factory(audio_material="metal_2", n_frames=n_frames)
    state = {
        "time": -1.0,
        "force": np.zeros(2, dtype=np.float32),
        "energy": np.zeros(2, dtype=np.float32),
        "ring": np.full((2, 64, n_frames), -8.0, dtype=np.float32),
    }
    for step in range(40):
        force, speed, fill = _contact(step)
        mel, impulse, activity = _legacy_step(
            state, sensor, step / 30.0, force, speed, fill
        )
        actual = sensor.ingest(step / 30.0, force, speed, fill)
        np.testing.assert_array_equal(actual, mel)
        np.testing.assert_array_equal(sensor.data.impulse_j, impulse)
        np.testing.assert_array_equal(sensor.data.activity, activity)
        np.testing.assert_array_equal(sensor.data.force_n, force)
        np.testing.assert_array_equal(sensor.data.speed_m_s, speed)


def test_hot_path_reuses_invariants_and_buffers(
    sensor_factory, monkeypatch
) -> None:
    sensor = sensor_factory()
    sensor.ingest(0.0, 2.0, 0.4)
    buffers = (
        sensor._mel_ring, sensor.data.mel_patch,
        sensor._material_spectrum, sensor._friction_spectrum,
        sensor._traces[0]._contact_chunks[0],
        sensor._traces[0]._impulse_chunks[0],
    )

    def unexpected(*_args, **_kwargs):
        raise AssertionError("hot path rebuilt a cached invariant")

    monkeypatch.setattr(audio_module.np, "linspace", unexpected)
    monkeypatch.setattr(audio_module, "material_spectrum", unexpected)
    for step in range(1, 101):
        sensor.ingest(step / 30.0, 1.0 + step, 0.4)

    current = (
        sensor._mel_ring, sensor.data.mel_patch,
        sensor._material_spectrum, sensor._friction_spectrum,
        sensor._traces[0]._contact_chunks[0],
        sensor._traces[0]._impulse_chunks[0],
    )
    assert all(old is new for old, new in zip(buffers, current))
    assert len(sensor._traces[0]._contact_chunks) == 1


def test_trace_crosses_chunk_boundary_in_order() -> None:
    trace = ContactTrace()
    for step in range(2050):
        trace.append(step, step + 1, step + 2, step + 3, step + 4, step + 5)

    values = trace.driver_arrays()
    assert len(trace._contact_chunks) == 9
    assert len(trace._impulse_chunks) == 9
    np.testing.assert_array_equal(values["times"], np.arange(2050))
    np.testing.assert_array_equal(
        values["impulse_energy_j"], np.arange(2050) + 5
    )
    assert all(value.dtype == np.float64 for value in values.values())


def test_trace_allocates_impulse_storage_only_when_needed() -> None:
    trace = ContactTrace()
    trace.append(0.0, 1.0, 0.0, 0.0, 0.0)

    assert trace._impulse_chunks == []
    values = trace.driver_arrays()
    assert values["impulse_times"].shape == (0,)
    assert values["impulse_energy_j"].shape == (0,)


def test_driver_export_preserves_order_dtype_and_empty_defaults(
    sensor_factory, tmp_path
) -> None:
    sensor = sensor_factory()
    for step in range(3):
        sensor.ingest(10.0 + step / 30.0, 2.0 + step, 0.3, 0.25)
    path = sensor.save_contact_driver(tmp_path / "driver.npz", env=1)

    with np.load(path) as driver:
        assert driver.files == [
            "times", "force_n", "speed_m_s", "activity", "fill_fraction",
            "impulse_times", "impulse_energy_j", "duration_s",
            "audio_meta_json", "mic_id", "mic_pose", "mic_bind",
            "mic_local_pose",
        ]
        np.testing.assert_array_equal(
            driver["times"], np.array([10.0, 10.0 + 1.0 / 30.0,
                                       10.0 + 2.0 / 30.0]) - 10.0
        )
        np.testing.assert_array_equal(driver["force_n"], [2.0, 3.0, 4.0])
        np.testing.assert_array_equal(
            driver["impulse_times"], driver["times"]
        )
        assert all(
            driver[name].dtype == np.float64
            for name in driver.files
            if name not in {"audio_meta_json", "mic_id", "mic_bind"}
        )
    empty_sensor = sensor_factory()
    empty = empty_sensor.save_contact_driver(tmp_path / "empty.npz", env=0)
    with np.load(empty) as driver:
        np.testing.assert_array_equal(driver["times"], [0.0])
        np.testing.assert_array_equal(driver["force_n"], [0.0])
        assert driver["impulse_times"].shape == (0,)


def test_reset_discards_trace_and_restores_window(sensor_factory) -> None:
    sensor = sensor_factory()
    sensor.ingest(1.0, 2.0, 0.5, 0.25)
    published = sensor.data.mel_patch.copy()
    sensor.reset_traces()

    np.testing.assert_array_equal(sensor.data.mel_patch, published)
    np.testing.assert_array_equal(sensor._mel_ring, -8.0)
    values = sensor._traces[0].driver_arrays()
    np.testing.assert_array_equal(values["times"], [0.0])
    assert values["impulse_times"].shape == (0,)
