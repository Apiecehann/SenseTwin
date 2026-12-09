"""Generic plate calibration: boundary loss and port coupling profiles."""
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


@dataclass(frozen=True)
class PlateProfile:
    """Scene-supplied calibration for a plate's loss and port model.

    The profile only sets how a plate loses energy into its boundary and how
    its ports couple to the modes. Radiation is never a profile choice: every
    plate carries the coherent Rayleigh aperture from `physics/radiation.py`,
    which is the one scale for both a plate's radiated pressure and its
    radiation damping. ``physical_ports`` keeps port maps tied to modal mass;
    the legacy mode instead folds radiation weights into every port, which is
    valid only when no junction uses an area port.
    """

    boundary_eta: float = 0.0
    damping_scale: float = 1.0
    local_mass_kg: float | None = None
    resolved_contact: bool = False
    legacy_weights: bool = True
    corner_rolloff: bool = True
    port_factor: float = 0.5
    isotropic_basis: bool = False
    flat_pickup: bool = False
    physical_ports: bool = False

    def __post_init__(self) -> None:
        _finite("boundary_eta", self.boundary_eta)
        if self.boundary_eta < 0.0:
            raise ValueError("Plate boundary_eta must be non-negative")
        _positive("damping_scale", self.damping_scale)
        if self.local_mass_kg is not None:
            _positive("local_mass_kg", self.local_mass_kg)
        _positive("port_factor", self.port_factor)
