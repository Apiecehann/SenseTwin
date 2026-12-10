"""Turn a compiled scene's modes into body rows through a family calibration.

The scene decides which modes exist; the body decides what each mode costs.
A family calibration enumerates its own candidates, and this module pairs
them with the scene's records by label and nearest frequency. A candidate
with no record is dropped, because the scene owns the mode set. A record
with no candidate is a scene mode the family has not calibrated yet, which is
a hard error: a row built without a family formula would invent a cost.
"""
from __future__ import annotations


def relabel(rule_name: str, label: str) -> str:
    """The body family label a scene coordinate belongs to."""
    if label.startswith("plate_") and rule_name in {"flat_plate", "table"}:
        return "plate"
    if rule_name == "solid_block" and label.startswith("block_"):
        if label == "block_heave":
            return "support_heave"
        return "support_rock"
    if rule_name == "open_cyl_vessel":
        if label.startswith("floor_axisymmetric"):
            return "floor"
        if label == "beam_axial":
            return "wall_junction"
    return label


def map_label(rule_name: str, record) -> str:
    """The body family label a scene mode belongs to."""
    return relabel(rule_name, record.label)


def _nearest(candidates: list, label: str, hz: float):
    """Remove and return the closest same-label candidate, if any."""
    best = None
    best_delta = None
    for index, row in enumerate(candidates):
        if row.label != label:
            continue
        delta = abs(row.hz - hz)
        if best_delta is None or delta < best_delta:
            best, best_delta = index, delta
    return None if best is None else candidates.pop(best)


def select(candidates: list, records, rule_name: str, state) -> list:
    """Pair every scene record with one family candidate."""
    rows = []
    for record in records:
        label = map_label(rule_name, record)
        match = _nearest(candidates, label, float(record.hz))
        if match is None:
            raise ValueError(
                f"scene mode {record.label!r} has no {rule_name} calibration"
            )
        rows.append(match._replace(label=label, hz=float(record.hz)))
    return rows

