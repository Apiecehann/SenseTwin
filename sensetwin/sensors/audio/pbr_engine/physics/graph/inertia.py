"""Self-describing generalized modal inertia and its SI coordinate unit."""
from __future__ import annotations

import math
from dataclasses import dataclass

_COORDINATE_UNITS = {
    "length": "kg",
    "volume_displacement": "kg/m^4",
}


@dataclass(frozen=True)
class ModalInertia:
    """One coordinate's inertia value, generalized coordinate and SI unit."""

    value: float
    coordinate: str
    unit: str

    def __post_init__(self):
        if not math.isfinite(self.value) or self.value <= 0.0:
            raise ValueError("Modal inertia must be positive and finite")
        expected = _COORDINATE_UNITS.get(self.coordinate)
        if expected is None or self.unit != expected:
            raise ValueError("Modal inertia coordinate and SI unit disagree")


def mass_inertia(value: float) -> ModalInertia:
    """Inertia of a length coordinate, in kg."""
    return ModalInertia(float(value), "length", "kg")


def volume_inertia(value: float) -> ModalInertia:
    """Inertance of a volume-displacement coordinate, in kg/m^4."""
    return ModalInertia(float(value), "volume_displacement", "kg/m^4")
