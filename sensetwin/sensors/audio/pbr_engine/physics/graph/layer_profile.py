"""Scene calibration for a compliant layer on a rigid backing."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LayerProfile:
    """Load footprint, boundary loss and port normalization for a layer."""

    load_radius_m: float
    boundary_eta: float = 0.0
    damping_scale: float = 1.0
    local_mass_kg: float | None = None
    port_factor: float = 0.5
    velocity_fraction: float | None = None
    corner_rolloff: bool = False
    load_depth_m: float | None = None
    load_mass_kg: float | None = None
    load_modulus_pa: float | None = None
    load_poisson: float | None = None

    def __post_init__(self) -> None:
        _positive("load_radius_m", self.load_radius_m)
        _non_negative("boundary_eta", self.boundary_eta)
        _positive("damping_scale", self.damping_scale)
        _positive("port_factor", self.port_factor)
        if self.local_mass_kg is not None:
            _positive("local_mass_kg", self.local_mass_kg)
        _validate_fraction(self.velocity_fraction)
        _validate_load_fields(self)
        _validate_poisson(self.load_poisson)


def _validate_fraction(value: float | None) -> None:
    if value is None:
        return
    if not 0.0 <= value <= 1.0:
        raise ValueError("Layer velocity_fraction must be in [0, 1]")


def _validate_load_fields(profile: LayerProfile) -> None:
    for name in ("load_depth_m", "load_mass_kg", "load_modulus_pa"):
        value = getattr(profile, name)
        if value is not None:
            _positive(name, value)


def _validate_poisson(value: float | None) -> None:
    if value is None:
        return
    if not math.isfinite(value) or not 0.0 <= value < 0.5:
        raise ValueError("Layer load_poisson must be in [0, 0.5)")


def _positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"LayerProfile.{name} must be positive and finite")


def _non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"LayerProfile.{name} must be finite and non-negative"
        )
