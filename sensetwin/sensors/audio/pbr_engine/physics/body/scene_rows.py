"""Turn a compiled scene's modes into body rows through a family calibration.

The scene decides which modes exist; the body decides what each mode costs.
A family calibration enumerates its own candidates, and this module pairs
them with the scene's records by label and nearest frequency. A candidate
with no record is dropped, because the scene owns the mode set. A record
with no candidate is a scene mode the family has not calibrated yet: it is
either a hard error or, for the closed box, a generic panel/cavity/frame row.
"""
from __future__ import annotations

import numpy as np

from ..face_value import value as face_value
from .mode_row import ModeRow

_BOX_LABELS = {
    "air_piston": "cavity",
    "air_axial": "cavity",
    "beam_bend": "frame",
}


def relabel(rule_name: str, label: str) -> str:
    """The body family label a scene coordinate belongs to."""
    if label.startswith("plate_") and rule_name in {"flat_plate", "table"}:
        return "plate"
    if rule_name == "closed_hollow_box":
        return _BOX_LABELS.get(label, label)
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


def _face_area(face) -> float:
    """The radiating area of a face, split by its first two orders."""
    if face is None or len(face.dims) < 2:
        return 0.0
    area = float(face.dims[0]) * float(face.dims[1])
    for order in face.order[:2]:
        if order > 0:
            area /= order
    return area


def _face_pickup(state, face) -> np.ndarray:
    if face is None:
        return np.ones(len(state.points))
    radius = float(state.contact_radius_m or 0.0)
    return np.asarray(
        [face_value(face, point, radius) for point in state.points],
        dtype=float,
    )


def generic_row(state, record, label: str) -> ModeRow:
    """A scene mode the family has no closed-form row for."""
    return ModeRow(
        label=label,
        hz=float(record.hz),
        pickup=_face_pickup(state, record.face),
        mass=float(record.mass_kg),
        weight=1.0,
        extra_eta=0.0,
        area=_face_area(record.face),
        wavenumbers=record.wavenumbers,
        face=record.face,
    )


def select(candidates: list, records, rule_name: str, state,
           fallback=None) -> list:
    """Pair every scene record with one family candidate."""
    rows = []
    for record in records:
        label = map_label(rule_name, record)
        match = _nearest(candidates, label, float(record.hz))
        if match is not None:
            rows.append(match._replace(label=label, hz=float(record.hz)))
        elif fallback is not None:
            rows.append(fallback(state, record, label))
        else:
            raise ValueError(
                f"scene mode {record.label!r} has no {rule_name} calibration"
            )
    return rows

