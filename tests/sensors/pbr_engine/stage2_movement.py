"""The stage's canary movements against ``golden_v4``.

A canary moves when a sustained contact changes the physics the stage owns:
the receiver and the bench it rests on are one contact group, so the strike's
work reaches the bench through the contact junction, the bench's surface
radiates once as a member, and the striker's reaction drives its own group
with the opposite sign. The bench's old rows carried a calibrated coupling
factor instead, which is the level that moves here.

The stage keeps the no-re-record rule: every movement is stated with its old
and new peak, RMS and spectral centroid and the reason it moved, and
``--check-known`` accepts this table beside ``golden_ledger.DEBT``. A canary
that moves without an entry still fails.
"""
from __future__ import annotations

import math

import numpy as np

from debt_metrics import db, metrics

# The tolerance a recorded movement is held to. A render is deterministic on
# one machine, so a movement is compared much more tightly than a debt: a
# different physics change must not pass as this one.
_PEAK_DB_TOL = 0.05
_CENTROID_RTOL = 5.0e-3
_DIFF_RTOL = 1.0e-3

MOVEMENT: dict[str, dict] = {
    "wood_light": {
        "old_peak": 0.08170175552368164,
        "new_peak": 0.062046722,
        "old_rms": 0.002490560503017026,
        "new_rms": 0.001563384,
        "old_centroid_hz": 2094.5008134923182,
        "new_centroid_hz": 1422.1154,
        "peak_db": -2.390251,
        "rms_db": -4.044628,
        "max_abs_diff": 0.102486040,
        "reason": (
            "the receiver and the bench are one contact group: the strike's "
            "work reaches the table through the contact junction and the "
            "bench radiates as a member, so the block's high band loses "
            "level to the bench's low band; the striker's reaction also "
            "drives its own group with the opposite sign"
        ),
    },
    "wood_strong": {
        "old_peak": 0.8954078555107117,
        "new_peak": 0.525933087,
        "old_rms": 0.022426142681734523,
        "new_rms": 0.011521358,
        "old_centroid_hz": 3009.6361182951623,
        "new_centroid_hz": 1834.2574,
        "peak_db": -4.621808,
        "rms_db": -5.785018,
        "max_abs_diff": 0.818817019,
        "reason": (
            "same binding as wood_light: the coupled bench carries the "
            "strike's work, the block's high band gives level to the "
            "bench's low band, and the striker's reaction carries its own "
            "sign"
        ),
    },
    "mat": {
        "old_peak": 0.07363194227218628,
        "new_peak": 0.074003249,
        "old_rms": 0.004816172307756934,
        "new_rms": 0.004858294,
        "old_centroid_hz": 206.31764315447614,
        "new_centroid_hz": 206.8703,
        "peak_db": 0.043691,
        "rms_db": 0.075636,
        "max_abs_diff": 0.001329377,
        "reason": (
            "the pad's scene drive differs from the body calibration by "
            "0.2% and its bench is now a coupled member rather than rows, "
            "so the level moves by less than a tenth of a decibel"
        ),
    },
}

_KEYS = frozenset({
    "old_peak", "new_peak", "old_rms", "new_rms", "old_centroid_hz",
    "new_centroid_hz", "peak_db", "rms_db", "max_abs_diff", "reason",
})


def assert_movement(name: str, pcm, old_pcm) -> None:
    """The measured move must be exactly the one the table records."""
    entry = MOVEMENT[name]
    want = metrics(old_pcm)
    got = metrics(pcm)
    assert math.isclose(db(got[0], want[0]), entry["peak_db"],
                        abs_tol=_PEAK_DB_TOL), (name, "peak")
    assert math.isclose(db(got[1], want[1]), entry["rms_db"],
                        abs_tol=_PEAK_DB_TOL), (name, "rms")
    assert math.isclose(got[2], entry["new_centroid_hz"],
                        rel_tol=_CENTROID_RTOL), (name, "centroid")
    diff = float(np.max(np.abs(np.asarray(pcm, dtype=float)
                               - np.asarray(old_pcm, dtype=float))))
    assert math.isclose(diff, entry["max_abs_diff"], rel_tol=_DIFF_RTOL,
                        abs_tol=1.0e-12), (name, "max_abs_diff")
    assert float(np.max(np.abs(np.asarray(pcm, dtype=float)))) < 1.0, name


def entries_complete() -> None:
    """Every entry names its old and new values, its move and its reason."""
    for name, entry in MOVEMENT.items():
        assert set(entry) == _KEYS, name
        assert entry["reason"].strip(), name
        assert entry["peak_db"] != 0.0 or entry["max_abs_diff"] > 0.0, name
