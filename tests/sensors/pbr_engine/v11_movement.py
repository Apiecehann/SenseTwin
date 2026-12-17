"""Measured radiation repairs from v10 to v11.

Only the slide-hit, slide-miss and tape canaries move. The other eight renders
stay bit-identical, so the baseline follows mechanism-specific radiation
corrections rather than a global gain or spectrum transformation.
"""
from __future__ import annotations

import math

import numpy as np

from debt_metrics import db, metrics

MOVED = {
    "slide_hit": {
        "old": (0.0824546366930008, 0.0019885216945502936,
                997.6581585073499),
        "new": (0.08228089660406113, 0.0019516137386754132,
                974.6887402594152),
        "max_abs_diff": 0.00998709793202579,
        "reason": "slide modal patches use the quarter-ka piston radiation "
                   "impedance convention",
    },
    "slide_miss": {
        "old": (0.014632105827331543, 0.001605283410115309,
                755.9111471380404),
        "new": (0.014144199900329113, 0.0015604575748621714,
                705.1836472826631),
        "max_abs_diff": 0.00998709793202579,
        "reason": "slide modal patches use the quarter-ka piston radiation "
                   "impedance convention",
    },
    "tape": {
        "old": (0.11111979186534882, 0.016461963185136402,
                2076.0437943381817),
        "new": (0.06161491945385933, 0.009129023027814119,
                2085.5903387492885),
        "max_abs_diff": 0.04950487241148949,
        "reason": "authored sheet area and thickness set radiation scales "
                   "while continuous work remains bounded",
    },
}


def assert_record(name: str, pcm, old_pcm) -> None:
    """The measured move must match the approved v10-to-v11 record."""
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
