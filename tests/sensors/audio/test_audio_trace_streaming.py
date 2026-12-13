"""Explicit audio trace intent, masked reset and strict streaming artifacts."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.runtime.telemetry import (
    ArtifactIncompleteError, ChunkSpool, Record,
)
from sensetwin.sensors.audio.audio_sensor import AudioSensor, AudioSensorCfg


@pytest.fixture
def sensor(monkeypatch):
    base = AudioSensor.__mro__[1]
    monkeypatch.setattr(base, "_register_callbacks", lambda self: None)
    monkeypatch.setattr(base, "_initialize_impl", lambda self: None)
    cfg = AudioSensorCfg(prim_path="{ENV_REGEX_NS}/Robot", n_mels=8,
                         n_frames=4)
    result = AudioSensor(cfg)
    result._num_envs = 2
    result._device = "cpu"
    result._initialize_impl()
    return result


def _record(name, fields, *, seq):
    return Record("event", name, seq=seq, fields=tuple(fields.items()))


def test_generic_ingest_has_no_trace_and_intent_is_lane_selective(sensor):
    sensor.ingest(0.0, [1.0, 2.0])
    assert [len(trace["times"]) for trace in sensor._traces] == [0, 0]
    sensor.set_trace_intent(env_mask=np.array([True, False]))
    sensor.ingest(0.1, [1.0, 2.0])
    assert [len(trace["times"]) for trace in sensor._traces] == [1, 0]
    sensor.reset_traces(np.array([False, True]))
    assert [len(trace["times"]) for trace in sensor._traces] == [1, 0]


def test_save_without_trace_intent_refuses_incomplete_artifact(sensor,
                                                               tmp_path):
    with pytest.raises(RuntimeError, match="capture was not enabled"):
        sensor.save_contact_driver(tmp_path / "driver.npz")
    assert not (tmp_path / "driver.npz").exists()


def test_streamed_trace_keeps_no_episode_lists_and_round_trips(sensor,
                                                                 tmp_path):
    sensor.set_trace_intent()
    sensor.set_trace_spool(lambda env: ChunkSpool(tmp_path / str(env),
                                                  chunk_size=2), _record)
    for step in range(5):
        sensor.ingest(step / 30, [1.0 + step, 2.0])
    assert sensor._traces[0]["times"] == []
    path = sensor.save_contact_driver(tmp_path / "driver.npz")
    with np.load(path, allow_pickle=False) as payload:
        np.testing.assert_allclose(payload["times"], np.arange(5) / 30)
        np.testing.assert_allclose(payload["force_n"], np.arange(1.0, 6.0))
    assert (tmp_path / "0" / "manifest.jsonl").is_file()


def test_missing_stream_chunk_is_an_incomplete_scientific_artifact(sensor,
                                                                   tmp_path):
    sensor.set_trace_intent()
    sensor.set_trace_spool(lambda env: ChunkSpool(tmp_path / str(env),
                                                  chunk_size=1), _record)
    sensor.ingest(0.0, 1.0)
    sensor.ingest(0.1, 2.0)
    sensor._trace_spools[0]._close_handle()
    (tmp_path / "0" / "chunk-00000001.jsonl").unlink()
    with pytest.raises(ArtifactIncompleteError):
        sensor.save_contact_driver(tmp_path / "driver.npz")


def test_stable_ingest_does_not_rebuild_material_or_friction_shapes(
    sensor, monkeypatch
):
    import sensetwin.sensors.audio.audio_sensor as module

    def refused(*args, **kwargs):
        pytest.fail("stable ingest rebuilt a precomputed shape")

    sensor.set_trace_intent()
    monkeypatch.setattr(module, "material_spectrum", refused)
    monkeypatch.setattr(module, "friction_spectrum", refused)
    monkeypatch.setattr(np, "linspace", refused)
    first = sensor.ingest(0.0, [1.0, 2.0], [0.2, 0.3])
    second = sensor.ingest(0.1, [1.0, 2.0], [0.2, 0.3])
    assert first.dtype == second.dtype == np.float32
    assert np.isfinite(first).all() and np.isfinite(second).all()
    assert first.shape == second.shape == (2, 8, 4)


def test_diagnostic_failure_does_not_change_control_result(sensor):
    class Broken:
        def scalar(self, name, value):
            raise RuntimeError("diagnostic sink failed")

    expected = sensor.ingest(0.0, [1.0, 2.0])
    sensor.reset_traces()
    sensor.set_telemetry(Broken())
    actual = sensor.ingest(0.0, [1.0, 2.0])
    np.testing.assert_array_equal(actual, expected)
