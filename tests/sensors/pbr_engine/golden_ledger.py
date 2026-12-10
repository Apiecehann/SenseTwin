"""The canary debt against ``golden_v4``.

The scene migration removes the body's legacy shape dispatch. A canary that
moves while its family is knowingly incomplete is debt, not a new standard:
``golden_v4`` remains the intended sound, ``--update`` is not used, and a
later stage must repay the entry or carry it into that stage's baseline.

The box held the last two entries, and neither can be repaid by a binding.
The legacy family's two ``frame`` rows partitioned the strike force at the
tap (pickup ``1 - centre``); they were never coupled to a panel. The graph's
plate element compiles both of its edge conditions on bases that vanish on
the rim, so a rim port is a node of every mode and a contact, support or
glue junction there carries no work. Both box canaries are therefore stated
in the movement table, and this ledger is empty.
"""
from __future__ import annotations

DEBT: dict[str, dict] = {}

# Bounds that keep a debt canary in the same physical regime as its v4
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
