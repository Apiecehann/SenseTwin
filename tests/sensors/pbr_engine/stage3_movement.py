"""Measured vessel movements from golden_v5 to golden_v6.

The floor now meets the wall through five independent polar rim harmonics,
and a nested vessel meets its support through a distributed ring contact.
Only the two vessel canaries move; the other nine renders stay unchanged.
"""
from __future__ import annotations

import math

import numpy as np

from debt_metrics import db, metrics

MOVED = {
    "cup": {
        "old": (0.17279188334941864, 0.003580288767734565,
                2910.111185074304),
        "new": (0.33811166882514954, 0.0044461461663421785,
                3838.7258838515245),
        "max_abs_diff": 0.34271684288978577,
        "reason": "the floor rim carries the wall's ring family and the "
                  "distributed support replaces a pinned floor edge",
    },
    "nest": {
        "old": (0.1730392724275589, 0.0048924467920826815,
                4373.834343199131),
        "new": (0.4811234176158905, 0.03955538726827214,
                6707.388190488916),
        "max_abs_diff": 0.47973861917853355,
        "reason": "the nested vessel binds at its lip and the moving floor "
                  "rim restores wall/floor coupling",
    },
}


def assert_record(name: str, pcm, old_pcm) -> None:
    """The measured move must match the approved v5-to-v6 record."""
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
                        rel_tol=1.0e-12, abs_tol=1.0e-12)
