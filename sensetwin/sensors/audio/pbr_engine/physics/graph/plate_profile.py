"""Generic plate calibration: loss, radiation and port coupling profiles."""
from __future__ import annotations

from dataclasses import dataclass

import math


def _finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"Plate {name} must be finite")


def _positive(name: str, value: float) -> None:
    _finite(name, value)
    if value <= 0.0:
        raise ValueError(f"Plate {name} must be positive")


def _fraction(name: str, value: float) -> None:
    _finite(name, value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Plate {name} must be between 0 and 1")


@dataclass(frozen=True)
class PlateProfile:
    """Scene-supplied calibration for a plate's loss and radiation model.

    The defaults reproduce the legacy flat-plate conventions. A new graph
    assembly can omit the profile and use the physical plate defaults. The
    basis, area, weighting and pickup switches select a legacy table
    convention instead. ``physical_ports`` keeps port maps tied to modal
    mass; the legacy mode instead folds radiation weights into every port,
    which is valid only when no junction uses an area port.
    ``physical_radiation`` keeps the plate's own radiation resistance and
    uses the profile only for structural loss; the legacy radiation model
    is a single-plate pressure calibration and does not compose across
    multiple elements.
    """

    boundary_eta: float = 0.0
    damping_scale: float = 1.0
    velocity_fraction: float = 1.0
    local_mass_kg: float | None = None
    resolved_contact: bool = False
    legacy_weights: bool = True
    corner_rolloff: bool = True
    pressure_norm: bool = True
    port_factor: float = 0.5
    isotropic_basis: bool = False
    lobe_area: bool = True
    weighted_resistance: bool = False
    flat_pickup: bool = False
    physical_ports: bool = False
    physical_radiation: bool = False

    def __post_init__(self) -> None:
        _finite("boundary_eta", self.boundary_eta)
        if self.boundary_eta < 0.0:
            raise ValueError("Plate boundary_eta must be non-negative")
        _positive("damping_scale", self.damping_scale)
        _fraction("velocity_fraction", self.velocity_fraction)
        if self.local_mass_kg is not None:
            _positive("local_mass_kg", self.local_mass_kg)
        _positive("port_factor", self.port_factor)
