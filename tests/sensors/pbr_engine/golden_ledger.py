"""The canary debt against the current ``golden_v10`` baseline.

A canary that moves while its family is knowingly incomplete is unresolved
debt, not a new standard. The regression suite fails a listed canary
directly; debt never becomes an expected failure. ``--update`` is not used to
hide that movement, and this ledger must be empty at acceptance.

The box held the last two historical entries. The legacy family's two
``frame`` rows partitioned the strike force at the tap (pickup
``1 - centre``); they were never coupled to a panel. The migration added local
edge-point coordinates and a rigid frame element, but the current box scene
deliberately adopts neither. Both box canaries are therefore recorded
baseline values, and this ledger is empty.
"""
from __future__ import annotations

DEBT: dict[str, dict] = {}

# Bounds that keep any debt canary in the same physical regime as its v10
# reference. They are deliberately wide: the point is to catch a runaway
# model, not to re-impose the old assumption. The 16 dB reach was set by the
# box's unbound rim, the widest move a scene could state and still describe
# the same object; it bounds any later entry the same way.
REALITY = {
    "max_abs_db": 16.0,
    "centroid_ratio_low": 0.5,
    "centroid_ratio_high": 2.5,
    "peak_max": 0.98,
}
