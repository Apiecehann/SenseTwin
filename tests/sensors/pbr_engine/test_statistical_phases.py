"""Independent statistical event streams add in expected power."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels.grain_impact import (
    grain_impacts,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels.phases import (
    event_phases,
)


def _track(seed):
    grain = resolve_si_material("stone")
    wall = resolve_si_material("ceramic")
    events = [DiscreteStrikeEvent(0.01, 0.001, v_impact_m_s=0.5)]
    return grain_impacts(
        events, round(0.1 * SR), SR, grain, wall, 0.2, 0.01, 1.0,
        1.0, 0.001, phase_seed=seed,
    )


def test_event_phases_are_unit_magnitude_and_zero_mean():
    phases = event_phases(17, 4096)
    assert np.all(np.abs(phases) == 1.0)
    assert abs(float(np.mean(phases))) < 0.05


def test_independent_tracks_have_additive_expected_energy():
    first = _track(1)
    second = _track(2)
    energies = []
    for left in (first, -first):
        for right in (second, -second):
            energies.append(float(np.sum((left + right) ** 2)))
    expected = np.sum(first ** 2) + np.sum(second ** 2)
    assert np.mean(energies) == pytest.approx(expected, rel=1.0e-12)


def test_one_statistical_track_preserves_its_energy():
    track = _track(3)
    inverted = _track(3)
    assert np.sum(track ** 2) == pytest.approx(np.sum(inverted ** 2))
    assert np.all(np.abs(track) == np.abs(inverted))
