"""The canaries the single-assumption migration is allowed to move.

``golden_v3`` stays as the movement reference: a canary must match its
measured entry here, so an unlisted change fails. ``golden_v4`` is the
current bit baseline for the one operator.

Every canary now carries a face, so the 4 pi aperture and the restored
conversion touch all of them; the v3 comparison is a movement ledger, not a
bit gate. The one conversion itself is verified by its linearity test.
"""
from __future__ import annotations

from sensetwin.sensors.audio.pbr_engine.render.constants import (
    GLOBAL_MIC_GAIN,
)

# The conversion golden_v3 was recorded with. It is the same number, so a
# path the migration does not touch still reproduces v3.
V3_MIC_GAIN = 0.186
GLOBAL_FACTOR = GLOBAL_MIC_GAIN / V3_MIC_GAIN

# canary -> (migration stage, physical reason)
MOVED_BY: dict[str, tuple[str, str]] = {
    "cup": ("S1", "the open vessel's wall and floor radiate the one "
            "free-field aperture; the rim and floor contacts drive the true "
            "lobes"),
    "box_center": ("S1", "the closed box's lid and frame radiate the one "
                   "aperture instead of the legacy port mask"),
    "box_edge": ("S1", "the closed box's lid and frame radiate the one "
                 "aperture instead of the legacy port mask"),
    "wood_light": ("S1", "the block's bulk families now carry physical "
                   "bending, axial-pair, torsion and continuum faces, and "
                   "the block rests on the table object, whose frame carries "
                   "the low band"),
    "wood_strong": ("S1", "the block's bulk families now carry physical "
                    "bending, axial-pair, torsion and continuum faces, and "
                    "the block rests on the table object, whose frame carries "
                    "the low band"),
    "nest": ("S1", "the nested shells radiate the one aperture; the point "
             "contact on the rim couples every circumferential lobe, and the "
             "rim rests on the table object's frame"),
    "slide_hit": ("S1", "the sliding block's own bank now carries the one "
                  "aperture, so its bulk modes are no longer a statistical "
                  "estimate, and it rests on the table object's frame"),
    "slide_miss": ("S1", "the contact-compliance face is now one free-field "
                   "disk pair on the one aperture, and the block rests on the "
                   "table object's frame"),
    "mat": ("S1", "the pad compression and shear modes radiate a physical "
            "pad piston instead of the area-efficiency fallback"),
    "tape": ("S1", "the contact-compliance face is now one free-field disk "
             "pair on the one aperture, and the block rests on the table "
             "object's frame"),
}

# canary -> measured movement against golden_v3, in dB and Hz
MOVEMENT: dict[str, dict[str, float]] = {
    "cup": {"peak_db": -1.68, "rms_db": -4.35, "centroid_hz": 2910.1},
    "box_center": {"peak_db": -5.99, "rms_db": -5.21, "centroid_hz": 652.1},
    "box_edge": {"peak_db": -3.56, "rms_db": -3.74, "centroid_hz": 650.8},
    "wood_light": {"peak_db": -1.81, "rms_db": -1.33, "centroid_hz": 2094.5},
    "wood_strong": {"peak_db": 1.73, "rms_db": 1.48, "centroid_hz": 3009.6},
    "nest": {"peak_db": -4.58, "rms_db": -4.55, "centroid_hz": 4373.8},
    "slide_hit": {"peak_db": -1.61, "rms_db": -0.49, "centroid_hz": 933.7},
    "slide_miss": {"peak_db": -0.30, "rms_db": 0.29, "centroid_hz": 755.9},
    "mat": {"peak_db": -5.32, "rms_db": -5.43, "centroid_hz": 206.3},
    "tape": {"peak_db": 0.67, "rms_db": 0.77, "centroid_hz": 2076.0},
}

# A movement outside the reality envelope must be named here with its reason.
# The table object's frame moved the two low-band entries back inside the
# envelope, so their old exception is gone; the cup's centroid ratio stays
# named because a 2.2x shift is still the model's own high-order balance.
EXCEPTIONS: dict[str, str] = {
    "cup": "the exact wall aperture with true rim/floor lobe pickups moves "
           "the ring centroid by 2.2x; the open vessel's own high-order "
           "balance is the model answer, not a level error",
}

# Bounds that keep a moved canary in the same physical regime as its
# reference. They are deliberately wide: the point is to catch a runaway
# model, not to re-impose the old assumption.
REALITY = {
    "max_abs_db": 12.0,
    "centroid_ratio_low": 0.5,
    "centroid_ratio_high": 2.5,
    "peak_max": 0.98,
}



