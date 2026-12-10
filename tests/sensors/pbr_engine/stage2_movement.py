"""The canaries that moved against ``golden_v4`` and why.

A canary moves when the stage changes the physics it owns. Most entries are a
binding change: the receiver and the bench it rests on are one contact group,
so the strike's work reaches the bench through the contact junction, the bench
radiates once as a member, and the striker's reaction drives its own group with
the opposite sign.

An entry can also state a limit. The closed box is six panels sharing one
cavity, and the legacy family's two frame rows were a partition of the strike
force at the tap rather than a joint. The graph's plate element makes the rim
a node of every mode it compiles, so no junction at the rim can carry work and
the frame cannot become a member: the rim strike keeps the scene's quieter
answer.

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
    "box_center": {
        "old_peak": 0.037261757999658585,
        "new_peak": 0.07597948610782623,
        "old_rms": 0.001754215898242759,
        "new_rms": 0.0031698865329315867,
        "old_centroid_hz": 652.1113589006177,
        "new_centroid_hz": 562.1419960003651,
        "peak_db": 6.188660218201354,
        "rms_db": 5.139213482861588,
        "max_abs_diff": 0.03895273804664612,
        "reason": (
            "six panels share one cavity instead of the family's one struck "
            "panel with a sealed-lid pair and two frame beams: every panel "
            "radiates, the enclosed air is no longer a source of its own "
            "because its motion is the panels', and the contact's series "
            "compliance is the struck panel's assembled modes rather than a "
            "one-lid Ritz pair"
        ),
    },
    "box_edge": {
        "old_peak": 0.06569405645132065,
        "new_peak": 0.015023896470665932,
        "old_rms": 0.002881709262592314,
        "new_rms": 0.0006711710297663645,
        "old_centroid_hz": 650.8158064466177,
        "new_centroid_hz": 605.2735814199463,
        "peak_db": -12.814869942509794,
        "rms_db": -12.656339199794477,
        "max_abs_diff": 0.06281438539735973,
        "reason": (
            "the legacy frame rows carried a pickup of 1 - centre, a "
            "partition of the strike force at the tap, and the scene cannot "
            "restate them as members: the plate element compiles both edge "
            "conditions on bases that vanish on the rim, so a rim port is a "
            "node of every mode and a contact, support or glue junction "
            "there carries no work. A rail tied to the rim compiles silent "
            "(pickup below 1e-12), so a rim strike reaches the panels only "
            "through the cavity air"
        ),
    },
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
    "guide": {
        "old_peak": 0.07797538489103317,
        "new_peak": 0.14785294234752655,
        "old_rms": 0.0035088093132052273,
        "new_rms": 0.012175133597882028,
        "old_centroid_hz": 723.0347468326813,
        "new_centroid_hz": 955.7129163373064,
        "peak_db": 5.557448889766534,
        "rms_db": 10.806279367530331,
        "max_abs_diff": 0.17374594882130623,
        "reason": (
            "the slab is a free plate carried by the legacy Hertz line "
            "springs of the measured fixture instead of one Ritz resonator: "
            "its three rigid coordinates and its bending modes are separate "
            "from the steel baseplate's and the bench's, all three radiate "
            "as members, and the fixture mass loads the slab through the "
            "line contact rather than through a condensed coupled basis. "
            "The plate element's bending basis is nodal on the rim, so the "
            "slab's free-edge low band sits above the legacy Ritz family; "
            "the line itself is interior and carries work"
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


MEASURED = frozenset({"guide"})
"""Movements whose family has no stored ``golden_v4`` waveform.

The rail family did not render in the canary set before this stage, so its
old render exists only as the measured metrics below. The new render is
pinned directly against ``new_peak``/``new_rms``/``new_centroid_hz``, and its
move from the recorded old value is checked as the recorded decibels.
"""


def assert_measured_movement(name: str, pcm) -> None:
    """A movement with no stored old waveform, checked against its metrics."""
    entry = MOVEMENT[name]
    got = metrics(pcm)
    assert math.isclose(got[0], entry["new_peak"], rel_tol=1.0e-6,
                        abs_tol=1.0e-12), (name, "new peak")
    assert math.isclose(got[1], entry["new_rms"], rel_tol=1.0e-6,
                        abs_tol=1.0e-12), (name, "new rms")
    assert math.isclose(db(got[0], entry["old_peak"]), entry["peak_db"],
                        abs_tol=_PEAK_DB_TOL), (name, "peak move")
    assert math.isclose(db(got[1], entry["old_rms"]), entry["rms_db"],
                        abs_tol=_PEAK_DB_TOL), (name, "rms move")
    assert math.isclose(got[2], entry["new_centroid_hz"],
                        rel_tol=_CENTROID_RTOL), (name, "centroid")
    assert entry["max_abs_diff"] > 0.0, name
    assert float(np.max(np.abs(np.asarray(pcm, dtype=float)))) < 1.0, name


def entries_complete() -> None:
    """Every entry names its old and new values, its move and its reason."""
    for name, entry in MOVEMENT.items():
        assert set(entry) == _KEYS, name
        assert entry["reason"].strip(), name
        assert entry["peak_db"] != 0.0 or entry["max_abs_diff"] > 0.0, name
