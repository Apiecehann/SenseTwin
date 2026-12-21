"""Measured modal-shape inertia corrections from v9 to v10.

Only the cup and nest canaries move. The other nine renders stay
bit-identical, so the correction changes shape-dependent generalized mass
rather than introducing a global gain or spectrum transformation.
"""
from __future__ import annotations

from debt_metrics import assert_movement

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
    assert_movement(MOVED[name], pcm, old_pcm)
