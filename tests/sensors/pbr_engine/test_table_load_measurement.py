"""The table-load scaffold measures captures but makes no model decision."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.measure_table_load import compare_table_load, measure_table_load


SR = 48000
BAND = (520.0, 604.0)


def _tone(decay=2.0):
    """A 562 Hz capture with a known exponential -30 dB time."""
    time = np.arange(5 * SR) / SR
    envelope = 10.0 ** (-3.0 * time / (2.0 * decay))
    return np.sin(2.0 * np.pi * 562.0 * time) * envelope


def test_measurement_reports_the_loaded_band_and_decay():
    report = measure_table_load(_tone(), SR, 0.0, BAND)
    assert report["spectral_peak_hz"] == pytest.approx(562.0, abs=1.0)
    assert report["t30_ms"] == pytest.approx(2000.0, rel=0.05)
    assert report["peak"] > 0.0
    assert not report["silent"]


def test_silence_has_no_decay_or_spectral_peak():
    report = measure_table_load(np.zeros(SR), SR, 0.0, BAND)
    assert report["silent"]
    assert report["spectral_peak_hz"] is None
    assert report["t30_ms"] is None


def test_comparison_records_both_captures_and_defers_the_decision():
    report = compare_table_load(
        _tone(2.0), _tone(1.0), SR, 0.0, BAND)
    assert report["t30_delta_ms"] == pytest.approx(-1000.0, rel=0.05)
    assert report["formal_decision"] == "pending_user_measurement_decision"


@pytest.mark.parametrize("band", [(0.0, 10.0), (600.0, 500.0),
                                  (500.0, 24000.0)])
def test_invalid_bands_are_rejected(band):
    with pytest.raises(ValueError, match="band_hz"):
        measure_table_load(_tone(), SR, 0.0, band)


def test_an_onset_outside_the_capture_is_rejected():
    with pytest.raises(ValueError, match="outside"):
        measure_table_load(_tone(), SR, 6.0, BAND)
