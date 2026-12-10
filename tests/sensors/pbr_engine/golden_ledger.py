"""The stage-1 debt against ``golden_v4``.

The scene migration removes the body's legacy shape dispatch. A canary that
moves does so because the scene cannot yet bind the objects the legacy path
composed heuristically: a body on the bench, the box's panels to its frame,
an open vessel's foot to the table. Those moves are debt, not a new
standard. ``golden_v4`` remains the intended sound, ``--update`` is not
used, and stage 2 must bring every entry back inside v4's tolerance.
"""
from __future__ import annotations

DEBT: dict[str, dict] = {
    "box_center": {
        "peak_db": 6.19,
        "rms_db": 5.14,
        "centroid_hz": 562.1,
        "max_abs_diff": 0.038953,
        "reason": (
            "the closed box is six panels sharing one cavity instead of one "
            "struck panel with a sealed-lid pair and two frame beams; all six "
            "radiate, the enclosed air is no longer a source of its own "
            "because its motion is the panels', the panel edges are held "
            "by the frame's boundary condition rather than by a frame member, "
            "and the contact's series compliance is the struck panel's own "
            "assembled mode set rather than a one-lid Ritz pair"
        ),
        "repay_in": "S2",
    },
    "box_edge": {
        "peak_db": -12.81,
        "rms_db": -12.65,
        "centroid_hz": 605.4,
        "max_abs_diff": 0.062810,
        "reason": (
            "an off-centre tap reaches the panels through the frame, which "
            "the assembly does not bind to the panel edges yet, so the six "
            "panels answer a rim strike far more quietly than v4's frame rows"
        ),
        "repay_in": "S2",
    },
}

# Bounds that keep a debt canary in the same physical regime as its v4
# reference. They are deliberately wide: the point is to catch a runaway
# model, not to re-impose the old assumption. The box edge's 12.7 dB drop is
# the frame path the assembly cannot state yet, so the bound reaches 16 dB.
REALITY = {
    "max_abs_db": 16.0,
    "centroid_ratio_low": 0.5,
    "centroid_ratio_high": 2.5,
    "peak_max": 0.98,
}
