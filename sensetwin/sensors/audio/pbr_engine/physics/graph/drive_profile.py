"""The family's point-drive convention, in the scene layer's own record.

A scene states the drive its body family states, so an assembled bank's
``pickup*gain`` is the same pressure the body resonator produces for the
same mode and the same port. Only the family's own numbers live here: the
half factor of the contact pickup, the per-mode weight rule the family
applies, the local mass the drive is referred to, and the transit band that
rolls the weights off. Radiation is never a profile choice; the aperture
stays the one Rayleigh operator.

The rule is a name, not a table: the weights follow from the modes the
element builds, exactly as ``body/body_modes.py`` derives them for its own
family.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

WEIGHT_RULES = frozenset({"uniform", "block", "order", "shell"})


def _finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"Drive {name} must be finite")


def _positive(name: str, value: float) -> None:
    _finite(name, value)
    if value <= 0.0:
        raise ValueError(f"Drive {name} must be positive")


@dataclass(frozen=True)
class DriveProfile:
    """How a family's point ports couple to its modes."""

    local_mass_kg: float
    port_factor: float = 0.5
    weight_rule: str = "uniform"
    taper_label: str = ""
    taper_hz: float = 0.0
    transit_corner_hz: float | None = None
    resolved_contact: bool = False
    axial_share: float = 0.5
    axisymmetric_weight: float | None = None

    def __post_init__(self) -> None:
        _positive("local_mass_kg", self.local_mass_kg)
        _positive("port_factor", self.port_factor)
        if self.weight_rule not in WEIGHT_RULES:
            raise ValueError(
                f"Drive weight_rule must be one of {sorted(WEIGHT_RULES)}"
            )
        if not math.isfinite(self.taper_hz) or self.taper_hz < 0.0:
            raise ValueError("Drive taper_hz must be non-negative")
        if self.transit_corner_hz is not None:
            _positive("transit_corner_hz", self.transit_corner_hz)
        if not math.isfinite(self.axial_share) or self.axial_share <= 0.0:
            raise ValueError("Drive axial_share must be positive")
        if self.axisymmetric_weight is not None:
            _positive("axisymmetric_weight", self.axisymmetric_weight)
