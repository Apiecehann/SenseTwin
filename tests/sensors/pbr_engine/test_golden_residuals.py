"""golden_v3 is the movement reference for the one-operator model.

Every canary's bank now carries a face, so the free-field aperture and the
restored conversion move all of them. Each movement must match its measured
entry in ``golden_ledger`` and stay inside the reality envelope, so a
re-record cannot hide an unrelated regression and the new sound cannot
silently leave the physical regime of its reference. The one conversion is
verified by its linearity test instead of a v3 bit gate.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from fixtures import golden_observations, make_renderer
from golden import GOLDEN_V3_PATH, load_golden
from golden_ledger import (
    EXCEPTIONS,
    GLOBAL_FACTOR,
    MOVED_BY,
    MOVEMENT,
    REALITY,
)

STAGES = {"S1", "S2", "S3"}
SR = 48000


@pytest.fixture(scope="module")
def rendered():
    renderer = make_renderer()
    return {
        name: renderer.render_mono_48k(obs)[0]
        for name, obs in golden_observations().items()
    }


def _metrics(pcm) -> tuple[float, float, float]:
    y = np.asarray(pcm, dtype=float)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    power = np.abs(np.fft.rfft(y)) ** 2
    frequency = np.fft.rfftfreq(len(y), 1.0 / SR)
    centroid = float(np.average(frequency, weights=power)) if power.sum() else 0.0
    return peak, rms, centroid


def _db(new: float, old: float) -> float:
    if old <= 0.0 or new <= 0.0:
        return 0.0
    return float(20.0 * math.log10(new / old))


def _scaled(pcm):
    """The waveform with the one global conversion divided out."""
    return np.asarray(pcm, dtype=float) / GLOBAL_FACTOR


def test_ledger_entries_are_complete_and_named():
    assert set(MOVED_BY) == set(MOVEMENT)
    assert set(EXCEPTIONS) <= set(MOVED_BY)
    for name, (stage, reason) in MOVED_BY.items():
        assert stage in STAGES, name
        assert reason.strip(), name
        assert set(MOVEMENT[name]) == {
            "peak_db", "rms_db", "centroid_hz"}, name


def test_the_ledger_covers_every_canary(rendered):
    assert set(MOVED_BY) == set(rendered)


def test_moved_canaries_match_the_measured_ledger(rendered):
    expected, _ = load_golden(GOLDEN_V3_PATH)
    for name in MOVED_BY:
        want = _metrics(expected[name])
        got = _metrics(_scaled(rendered[name]))
        entry = MOVEMENT[name]
        assert _db(got[0], want[0]) == pytest.approx(
            entry["peak_db"], abs=1.0), name
        assert _db(got[1], want[1]) == pytest.approx(
            entry["rms_db"], abs=1.0), name
        assert got[2] == pytest.approx(
            entry["centroid_hz"], rel=0.02), name


def test_moved_canaries_stay_inside_the_reality_envelope(rendered):
    expected, _ = load_golden(GOLDEN_V3_PATH)
    for name in MOVED_BY:
        want = _metrics(expected[name])
        got = _metrics(_scaled(rendered[name]))
        raw_peak = float(np.max(np.abs(np.asarray(rendered[name]))))
        assert np.isfinite(raw_peak) and raw_peak < REALITY["peak_max"], name
        if name in EXCEPTIONS:
            continue
        assert abs(_db(got[0], want[0])) <= REALITY["max_abs_db"], name
        assert abs(_db(got[1], want[1])) <= REALITY["max_abs_db"], name
        ratio = got[2] / want[2] if want[2] > 0.0 else 1.0
        assert (REALITY["centroid_ratio_low"]
                <= ratio <= REALITY["centroid_ratio_high"]), name

