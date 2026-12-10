"""Synthetic metric checks and mutation gates for Issue 3 references."""
from copy import deepcopy
import math

import numpy as np
import pytest

from pad_reference import landing_predicate
from rail_reference import (
    first_slab_bending_hz, mode_relative, rail_decay_predicate,
    rail_window_predicate,
)
from scripts.measure_single_tap import measure, window_bands


def decaying_tone():
    sr = 48000
    time = np.arange(int(.2*sr))/sr
    onset = .01
    active = np.maximum(time-onset, 0.)
    envelope = np.where(time >= onset, np.exp(-100*active), .001)
    return np.cos(2*math.pi*1000*time)*envelope, sr, onset


def test_measure_uses_documented_centered_drop_and_legacy_field():
    y, sr, onset = decaying_tone()
    hit = measure(y, sr, onset)
    assert hit["env_dbfs"][-10] == pytest.approx(-60)
    assert hit["env_dbfs"][20] == pytest.approx(20*math.log10(math.exp(-2)))
    assert hit["drop20_db"] == pytest.approx(-60-20*math.log10(math.exp(-2)))
    expected_legacy = 20*math.log10(math.exp(2))
    assert hit["drop20_from_peak_db"] == pytest.approx(expected_legacy)
    assert hit["drop20_db"] == pytest.approx(
        hit["env_dbfs"][-10]-hit["env_dbfs"][20])


def test_measure_windows_follow_onset_peak_and_settling_time():
    y, sr, onset = decaying_tone()
    hit = measure(y, sr, onset)
    assert hit["peak_delay_ms"] == pytest.approx(0., abs=.03)
    assert hit["t30_ms"] == pytest.approx(1000*math.log(math.sqrt(1000))/100,
                                          abs=.03)
    for name in ("attack", "body", "tail"):
        assert hit[name]["spectral_peak_hz"] == pytest.approx(1000., abs=25)
        assert hit["peak_relative_hann"][name]["spectral_peak_hz"] == (
            pytest.approx(1000., abs=25))


def test_window_bands_are_power_normalized_and_silence_is_explicit():
    sr = 48000
    time = np.arange(sr//10)/sr
    tone = np.sin(2*math.pi*1000*time)
    plain = window_bands(tone, sr)
    tapered = window_bands(tone, sr, taper=True)
    assert plain["bands_pct"][2] <= 1.
    assert plain["bands_pct"][3] == pytest.approx(100., abs=1.)
    assert sum(plain["bands_pct"]) == pytest.approx(100.)
    assert tapered["spectral_peak_hz"] == pytest.approx(1000., abs=1.)
    silent = window_bands(np.zeros(100), sr)
    assert silent["rms_dbfs"] is None and silent["bands_pct"] == [None]*8


def test_measure_rejects_an_onset_outside_capture():
    with pytest.raises(ValueError, match="outside"):
        measure(np.ones(100), 1000, 1.)


def synthetic_hit():
    return dict(
        peak_dbfs=-16., drop20_from_peak_db=10., t30_ms=65.,
        attack={"spectral_peak_hz": 1000., "max_240hz_pct": 90.},
        body={"spectral_peak_hz": 1000., "max_240hz_pct": 95.,
              "rms_dbfs": -30.},
        tail={"spectral_peak_hz": 1000., "max_240hz_pct": 93.,
              "rms_dbfs": -47.},
        peak_relative_hann={name: {"spectral_peak_hz": 1000.}
                            for name in ("attack", "body", "tail")},
    )


def test_mode_movement_mutation_is_rejected():
    expected = first_slab_bending_hz(.17)
    hit = synthetic_hit()
    assert rail_window_predicate(hit, expected)
    hit["body"]["spectral_peak_hz"] = expected*1.2
    assert not rail_window_predicate(hit, expected)
    assert not mode_relative(expected*1.2, expected)


def test_excessive_decay_mutations_are_rejected():
    expected = first_slab_bending_hz(.17)
    hit = synthetic_hit()
    assert rail_decay_predicate(hit, expected)
    fast = deepcopy(hit)
    fast["t30_ms"] = 1.
    assert not rail_decay_predicate(fast, expected)
    silent_tail = deepcopy(hit)
    silent_tail["tail"]["rms_dbfs"] = -100.
    assert not rail_window_predicate(silent_tail, expected)


def test_pad_level_drift_mutation_is_rejected():
    expected = -38.1
    assert landing_predicate(expected+.5, expected)
    assert landing_predicate(expected-1., expected)
    assert not landing_predicate(expected+2.1, expected)
    assert not landing_predicate(expected-2.1, expected)


def test_uncoupled_plate_is_not_accepted_as_the_coupled_mode():
    expected = first_slab_bending_hz(.17)
    assert not mode_relative(755., expected)
