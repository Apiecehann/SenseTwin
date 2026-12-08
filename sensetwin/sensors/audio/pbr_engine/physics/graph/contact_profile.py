"""Linearized contact calibration for a two-port contact junction."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ContactProfile:
    """Static load and curvature that linearize a Hertzian contact.

    The junction derives its tangent stiffness from the profile and the two
    element materials. Explicit junction stiffness and damping override the
    derived values.
    """

    load_n: float
    radius_m: float
    damping_ratio: float = 0.02
    effective_modulus_pa: float | None = None

    def __post_init__(self) -> None:
        _positive("load_n", self.load_n)
        _positive("radius_m", self.radius_m)
        _fraction("damping_ratio", self.damping_ratio)
        if self.effective_modulus_pa is not None:
            _positive("effective_modulus_pa", self.effective_modulus_pa)


def _finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"Contact {name} must be finite")


def _positive(name: str, value: float) -> None:
    _finite(name, value)
    if value <= 0.0:
        raise ValueError(f"Contact {name} must be positive")


def _fraction(name: str, value: float) -> None:
    _finite(name, value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Contact {name} must be between 0 and 1")
