"""Automatic listener PCM preserves raw physical pressure levels."""
from __future__ import annotations

import numpy as np
import pytest

from test_friction_render import N, _renderer, native_lib
from test_prepared_automatic_pairwise import (
    _measured_observation, _with_microphones,
)
from sensetwin.sensors.audio.pbr_engine.render import friction_prepared
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    PressureBudgetMixin,
)
from sensetwin.sensors.audio.pbr_engine.render.spatial import (
    render_spatial_48k,
)


@pytest.mark.parametrize("listener", [None, object()])
@pytest.mark.parametrize("pressure", [
    np.array([0.25, -0.5, 0.75, -0.125]),
    np.array([-2.0, -0.25, 0.5, 2.0]),
])
def test_prepared_preserves_pressure_for_reference_and_listener(
        listener, pressure, monkeypatch):
    prepared = friction_prepared.PreparedFrictionRender(
        (), len(pressure), {"friction_direct": False})
    monkeypatch.setattr(
        friction_prepared.PreparedFrictionRender, "render_raw",
        lambda self, renderer, direct: (pressure, {}))
    token = active_listener.set(listener)
    try:
        pcm, metadata = prepared.render(PressureBudgetMixin(), object())
    finally:
        active_listener.reset(token)
    expected = pressure.astype(np.float32)
    np.testing.assert_array_equal(pcm, expected)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert metadata["pressure_budget"]["clipped"] is False


def test_object_and_legacy_finalizers_preserve_pressure():
    renderer = PressureBudgetMixin()
    pressure = np.array([0.25, -0.5, 0.75, -0.125])
    expected = pressure.astype(np.float32)
    object_pcm, _ = renderer._finalize_object_pressure(pressure)
    observation = type("Observation", (), {
        "friction_sources": (), "events": (), "n_samples": len(pressure),
        "power_w_48k": np.zeros(len(pressure)),
    })()
    legacy_pcm, meta = renderer._finalize_pressure(pressure, observation)
    np.testing.assert_array_equal(object_pcm, expected)
    np.testing.assert_array_equal(legacy_pcm, expected)
    from sensetwin.sensors.audio.pbr_engine.core.constants import (
        AIR_IMPEDANCE, SR,
    )
    energy = 4 * np.pi * np.sum(pressure**2) / (AIR_IMPEDANCE * SR)
    assert meta["pressure_budget"]["source_reference_energy_j"] == (
        pytest.approx(energy))


def test_prepared_listener_rejects_nonfinite_pressure(monkeypatch):
    prepared = friction_prepared.PreparedFrictionRender(
        (), 2, {"friction_direct": False})
    pressure = np.array([np.nan, np.inf])
    monkeypatch.setattr(
        friction_prepared.PreparedFrictionRender, "render_raw",
        lambda self, renderer, direct: (pressure, {}))
    token = active_listener.set(object())
    try:
        with pytest.raises(ValueError, match="finite"):
            prepared.render(PressureBudgetMixin(), object())
    finally:
        active_listener.reset(token)


def test_automatic_spatial_pcm_equals_each_raw_pressure(
        native_lib, monkeypatch):
    renderer = _renderer(native_lib)
    raw = []
    render_raw = friction_prepared.PreparedFrictionRender.render_raw

    def capture(self, renderer, direct):
        pressure, metadata = render_raw(self, renderer, direct)
        raw.append(pressure.copy())
        return pressure, metadata

    monkeypatch.setattr(
        friction_prepared.PreparedFrictionRender, "render_raw", capture)
    observation = _with_microphones(_measured_observation())
    pcm, metadata = render_spatial_48k(renderer, observation)
    assert pcm.shape == (2, N)
    assert metadata["microphone_ids"] == ["mic_0", "mic_1"]
    assert len(raw) == 2
    for channel, pressure in zip(pcm, raw):
        np.testing.assert_array_equal(
            channel, pressure.astype(np.float32))
        assert channel.dtype == np.float32
        assert np.all(np.isfinite(channel))
