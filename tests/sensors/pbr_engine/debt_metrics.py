"""The metrics and bounds both canary records are measured with."""
from __future__ import annotations

import math

import numpy as np

from golden_ledger import DEBT, REALITY

SR = 48000


def metrics(pcm) -> tuple[float, float, float]:
    y = np.asarray(pcm, dtype=float)
    if not y.size:
        return 0., 0., 0.
    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y ** 2)))
    power = np.abs(np.fft.rfft(y)) ** 2
    frequency = np.fft.rfftfreq(len(y), 1.0 / SR)
    if not power.sum():
        return peak, rms, 0.
    return peak, rms, float(np.average(frequency, weights=power))


def db(new: float, old: float) -> float:
    if old <= 0.0 or new <= 0.0:
        return 0.0
    return float(20.0 * math.log10(new / old))


def assert_entry(name: str, pcm, old_pcm) -> None:
    """The measured move must be exactly the one the debt records."""
    entry = DEBT[name]
    want = metrics(old_pcm)
    got = metrics(pcm)
    assert math.isclose(db(got[0], want[0]), entry["peak_db"],
                        abs_tol=1.0), (name, "peak")
    assert math.isclose(db(got[1], want[1]), entry["rms_db"],
                        abs_tol=1.0), (name, "rms")
    assert math.isclose(got[2], entry["centroid_hz"],
                        rel_tol=0.02), (name, "centroid")
    diff = float(np.max(np.abs(np.asarray(pcm, dtype=float)
                               - np.asarray(old_pcm, dtype=float))))
    assert math.isclose(diff, entry["max_abs_diff"], rel_tol=1.0e-3,
                        abs_tol=1.0e-9), (name, "max_abs_diff")
    raw_peak = float(np.max(np.abs(np.asarray(pcm, dtype=float))))
    assert raw_peak < REALITY["peak_max"], name
    ratio = got[2] / want[2] if want[2] > 0.0 else 1.0
    assert (REALITY["centroid_ratio_low"] <= ratio
            <= REALITY["centroid_ratio_high"]), name
    assert abs(db(got[0], want[0])) <= REALITY["max_abs_db"], name
    assert abs(db(got[1], want[1])) <= REALITY["max_abs_db"], name


def assert_movement(entry, pcm, old_pcm):
    """Verify recorded spectra and level changes against both buffers."""
    old = metrics(old_pcm)
    new = metrics(pcm)
    np.testing.assert_allclose(old, entry["old"], rtol=1.0e-12)
    np.testing.assert_allclose(new, entry["new"], rtol=1.0e-12)
    assert math.isclose(db(new[0], old[0]),
                        db(entry["new"][0], entry["old"][0]), abs_tol=1.0e-9)
    assert math.isclose(db(new[1], old[1]),
                        db(entry["new"][1], entry["old"][1]), abs_tol=1.0e-9)
    difference = np.max(np.abs(np.asarray(pcm, dtype=float)
                               - np.asarray(old_pcm, dtype=float)))
    assert math.isclose(float(difference), entry["max_abs_diff"],
                        rel_tol=1.0e-9, abs_tol=1.0e-12)
