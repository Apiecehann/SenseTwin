"""Check ordered 48 kHz microphone acquisition on the point path."""

import numpy as np
import pytest

from sensetwin.sensors.audio import strict_session as strict
from sensetwin.sensors.audio.acquisition import Acquisition
from sensetwin.sensors.audio.audio_entry import measurement_model
from sensetwin.sensors.audio.audio_sensor import AudioKind
from sensetwin.sensors.audio.online_pbr import CausalMel, OnlinePBR
from sensetwin.sensors.kinds import SensorCfg
from tests.sensors.audio.test_strict_session import (
    Observer, Sensor, _captures, _control, _reject, _solver,
)


def _entry(name, **kwargs):
    return SensorCfg(name=name, kind="audio", bind="world", **kwargs)


@pytest.mark.parametrize("model", ["", "invented"])
def test_requires_known_model(model):
    with pytest.raises(ValueError, match="unknown microphone model"):
        AudioKind().build(_entry("mic", microphone_model=model))


@pytest.mark.parametrize("kwargs", [
    dict(microphone_overrides={"polar_pressure": 0.5}),
    dict(sample_rate=44100),
    dict(microphone_overrides={"bits": 0}),
])
def test_invalid_for_point_audio(kwargs):
    entry = _entry("mic", microphone_model="empirical_reference", **kwargs)
    with pytest.raises(ValueError):
        AudioKind().build(entry)


def _mic(name, gain):
    entry = _entry(
        name, microphone_model="empirical_reference",
        microphone_overrides=dict(
            gain_db=gain, response_fir=[0.25, 0.75], noise_rms_pa=0.5))
    sensor = Sensor()
    sensor.cfg = AudioKind().build(entry)
    return sensor


def test_digital_features_and_retry(monkeypatch):
    monkeypatch.setattr(strict, "render_measured_interval", _solver)
    sensors = _mic("left", -30), _mic("right", -24)
    client = OnlinePBR(Observer(), sensors, 987, strict.StrictRenderer(None))
    first, second = map(_control, _captures(2))
    opening = client.advance(first)
    saved = client.digital
    _reject(client, second)
    assert client.digital is saved
    closing = client.advance(second)
    np.testing.assert_array_equal(client.advance(second), closing)
    raw = np.concatenate((opening, closing), axis=1)
    assert raw.max() > 1
    models = tuple(measurement_model(s.cfg) for s in sensors)
    assert [m.gain_db for m in models] == [-30, -24]
    reference = Acquisition(models, seed=987).process(raw)
    codes = np.concatenate((saved.codes, client.digital.codes), axis=1)
    np.testing.assert_array_equal(codes, reference.codes)
    for sensor, row in zip(sensors, reference.samples, strict=True):
        expected = CausalMel(64, 16).push(row)
        np.testing.assert_array_equal(sensor._data.mel_patch, expected)


def test_refuse_pcm_renderer():
    from types import SimpleNamespace

    legacy = SimpleNamespace(render_stream_window=lambda _: (None, {}))
    with pytest.raises(ValueError, match="unclipped pressure"):
        strict.feature_session(legacy, 2)
