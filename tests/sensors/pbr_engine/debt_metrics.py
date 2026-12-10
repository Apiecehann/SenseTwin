"""The metrics and bounds both canary records are measured with."""
from __future__ import annotations

import math

import numpy as np

from golden_ledger import DEBT, REALITY

SR = 48000


def metrics(pcm) -> tuple[float, float, float]:
    y = np.asarray(pcm, dtype=float)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    power = np.abs(np.fft.rfft(y)) ** 2
    frequency = np.fft.rfftfreq(len(y), 1.0 / SR)
    centroid = float(np.average(frequency, weights=power)) if power.sum() else 0.0
    return peak, rms, centroid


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
