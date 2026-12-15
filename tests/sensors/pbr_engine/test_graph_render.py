"""Assembly rendering: dispatch, port mapping and long-clip stability."""
from __future__ import annotations

import numpy as np
import pytest

from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import sealed_box_lid


def _observation(spec, port_id="lid.center", n_samples=4800, energy=0.01,
                 normal=(0.0, 0.0, -1.0)):
    contact = ContactRecord(
        time_s=0.005, port_b=port_id, normal=normal,
    )
    return CausalSceneObservation(
        mechanism_kind="assembly_impact",
        duration_s=n_samples / SR,
        n_samples=n_samples,
        seed=0,
        primary_material="hardwood",
        mass_kg=0.05,
        assembly_spec=spec,
        events=[DiscreteStrikeEvent(
            0.005, energy, 1.0, 0.0003, contact=contact,
        )],
    )


def test_assembly_impact_returns_finite_pcm():
    pcm, meta = make_renderer().render_stream_window(
        _observation(sealed_box_lid())
    )
    assert pcm.shape == (4800,)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert np.max(np.abs(pcm)) > 0.0
    assert meta["active"] is True
    assert meta["modes"] == 2


def test_unknown_assembly_port_is_rejected():
    with pytest.raises(ValueError):
        make_renderer().render_stream_window(
            _observation(sealed_box_lid(), port_id="lid.missing")
        )


def test_a_missing_port_id_is_rejected():
    obs = _observation(sealed_box_lid())
    obs.events[0] = DiscreteStrikeEvent(0.005, 0.01, 1.0, 0.0003)
    with pytest.raises(ValueError):
        make_renderer().render_stream_window(obs)


def test_an_event_free_assembly_is_silent():
    obs = _observation(sealed_box_lid())
    obs.events = []
    pcm, meta = make_renderer().render_stream_window(obs)
    assert np.all(pcm == 0.0)
    assert meta["active"] is True


def test_ten_seconds_stay_finite_and_bounded():
    renderer = make_renderer()
    parts = [renderer.render_stream_window(
        _observation(sealed_box_lid(), n_samples=5 * SR))[0]
        for _ in range(2)]
    pcm = np.concatenate(parts)
    assert pcm.shape == (10 * SR,)
    assert np.all(np.isfinite(pcm))
    assert np.max(np.abs(pcm)) < 1.0e3
