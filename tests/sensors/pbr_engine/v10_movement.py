"""Measured modal-shape inertia corrections from v9 to v10.

Only the cup and nest canaries move. The other nine renders stay
bit-identical, so the correction changes shape-dependent generalized mass
rather than introducing a global gain or spectrum transformation.
"""
from __future__ import annotations

import math

import numpy as np

from debt_metrics import db, metrics

MOVED = {
    "cup": {
        "old": (0.38739484548568726, 0.01901545983310209,
                4299.995628935168),
        "new": (0.38739803433418274, 0.01900731662211873,
                4302.79839153407),
        "max_abs_diff": 0.009645344223827124,
        "reason": "clamped and simply supported disk mean-square inertia "
                  "aligns generalized mass with radiating shape",
    },
    "nest": {
        "old": (0.4824860990047455, 0.0434187538976416,
                6799.940135674234),
        "new": (0.480673223733902, 0.043416315454083296,
                6800.304835882611),
        "max_abs_diff": 0.00513613224029541,
        "reason": "shell cap lobe area integrals align body and graph "
                  "modal inertia with aperture pickups",
    },
}


def assert_record(name: str, pcm, old_pcm) -> None:
    """The measured move must match the approved v9-to-v10 record."""
    entry = MOVED[name]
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
