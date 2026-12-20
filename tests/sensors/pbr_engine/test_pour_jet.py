"""Causality, vessel sensitivity and empirical jet regression checks."""

import numpy as np
import pytest
from scipy.signal import welch

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.render.pour_jet import (
    ENERGY, JetStream, YIELD,
)


def _jet():
    return JetStream(42, .031, .11)


def _steady(volume):
    stream = _jet()
    blocks = []
    for _ in range(300):
        stream.admit(.01, volume, 7., 1.4, 1.e-6)
        blocks.append(stream.render(SR // 100))
        assert stream.emitted <= stream.budget
    return stream, np.concatenate(blocks)


def test_jet_requires_completed_work():
    stream = _jet()
    assert not stream.render(100).any()
    stream.admit(.02, 1., 8., 1., 0.)
    assert not stream.render(SR // 4).any()
    stream.admit(.02, 1., 8., 1., .0001)
    wave = stream.render(SR)
    energy = ENERGY * np.cumsum(wave**2)
    assert stream.emitted == pytest.approx(energy[-1], abs=1e-20)
    assert np.all(energy <= YIELD * stream.work)
    assert 0 < stream.emitted


def test_render_partition_preserves_wake():
    first = _jet()
    second = _jet()
    for stream in (first, second):
        stream.admit(.05, 50., 12., 1.5, 1e-5)
    expected = first.render(SR)
    chunks = (second.render(n) for n in (1, 733, 3266, SR - 4000))
    np.testing.assert_array_equal(expected, np.concatenate(list(chunks)))
    assert first.clusters == second.clusters > 0
    assert first.cursor == second.cursor == SR


@pytest.mark.parametrize("bad", [-1., np.inf, np.nan])
def test_invalid_evidence_precedes_mutation(bad):
    stream = _jet()
    initial = stream.column_hz
    with pytest.raises(ValueError):
        stream.admit(.01, 120., 7., bad, .1)
    assert stream.column_hz == initial
    assert stream.work == 0.


def _ridge(volume):
    stream, wave = _steady(volume)
    freq, power = welch(wave, SR, nperseg=4800)
    peak = freq[np.argmax(power)]
    assert abs(peak - stream.column_hz) < 50
    return peak


def test_ridge_tracks_actual_headspace():
    empty = _ridge(0.)
    assert 640 < empty < 700
    assert 1300 < _ridge(200.) < 1450


def test_steady_flow_has_intermittent_entrainment():
    stream, wave = _steady(15.)
    assert 60 < stream.clusters < 300
    energy = np.mean(wave.reshape(-1, SR // 100)**2, axis=1)
    lo, hi = np.percentile(10 * np.log10(energy), [5, 95])
    assert 18 < hi - lo < 35
    assert .38 < np.sort(energy)[-30:].sum() / energy.sum() < .8
    freq, power = welch(wave, SR, nperseg=2400)
    assert power[freq < 500].sum() < .03 * power.sum()
    assert .008 < power[freq > 6000].sum() / power.sum() < .1


def _arrivals(flow, speed):
    stream = _jet()
    stream.admit(.05, 10., flow, speed, .001)
    stream.render(SR)
    return stream.clusters


def test_entrainment_depends_on_inflow_and_approach():
    assert _arrivals(0., 2.) == 0
    assert _arrivals(6., 0.) == 0
    assert 0 < _arrivals(6., .2) < _arrivals(6., 2.)
