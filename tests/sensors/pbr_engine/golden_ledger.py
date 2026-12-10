"""The stage-1 debt against ``golden_v4``.

The scene migration removes the body's legacy shape dispatch. A canary that
moves does so because the scene cannot yet bind the objects the legacy path
composed heuristically: a body on the bench, the box's panels to its frame,
an open vessel's foot to the table. Those moves are debt, not a new
standard. ``golden_v4`` remains the intended sound, ``--update`` is not
used, and stage 2 must bring every entry back inside v4's tolerance.
"""
from __future__ import annotations

DEBT: dict[str, dict] = {}

# Bounds that keep a debt canary in the same physical regime as its v4
# reference. They are deliberately wide: the point is to catch a runaway
# model, not to re-impose the old assumption.
REALITY = {
    "max_abs_db": 12.0,
    "centroid_ratio_low": 0.5,
    "centroid_ratio_high": 2.5,
    "peak_max": 0.98,
}
