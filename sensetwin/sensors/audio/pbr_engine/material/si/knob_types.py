"""Knob vector that compiles to a material prior."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from math import isfinite, isinf, log10, sqrt
import re

from .knobs import _KNOB_NAMES, _validate_unit


@dataclass(frozen=True)
class PrincipledAcousticKnobs:
    """Disney-style orthogonal `[0, 1]` acoustic material parameter vector.

    Every knob lies in `[0, 1]`, interpolates perceptually (log-linear in SI for
    wave speed, density, damping, roughness, contact hardness, viscosity, grain
    radius, and fracture toughness), and compiles cleanly to a physical `SIMaterialPrior`.
    """
    rigidity: float = 0.75
    density: float = 0.50
    internal_damping: float = 0.50
    surface_roughness: float = 0.50
    contact_hardness: float = 0.65
    porosity_fibrous: float = 0.0
    friction: float = 0.30612244897959184
    fluid_viscosity: float = 0.0
    granular_coarseness: float = 0.0
    fracture_toughness: float = 0.0
    shell_hollowness: float = 0.0
    base_material: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        for k_name in _KNOB_NAMES:
            object.__setattr__(self, k_name, _validate_unit(k_name, getattr(self, k_name)))

    def to_dict(self) -> dict[str, float]:
        return {k_name: float(getattr(self, k_name)) for k_name in _KNOB_NAMES}

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "PrincipledAcousticKnobs":
        valid = set(_KNOB_NAMES)
        unknown = sorted(set(data) - valid)
        if unknown:
            raise ValueError(f"Unknown PrincipledAcousticKnobs fields: {unknown}")
        return cls(**{k: float(v) for k, v in data.items()})

    def with_overrides(self, **overrides: float) -> "PrincipledAcousticKnobs":
        valid = set(_KNOB_NAMES)
        unknown = sorted(set(overrides) - valid)
        if unknown:
            raise ValueError(f"Unknown PrincipledAcousticKnobs fields: {unknown}")
        return replace(self, **{k: _validate_unit(k, v) for k, v in overrides.items()})

    def lerp(self, other: "PrincipledAcousticKnobs", t: float) -> "PrincipledAcousticKnobs":
        if not isinstance(other, PrincipledAcousticKnobs):
            raise TypeError(f"Expected PrincipledAcousticKnobs, got {type(other).__name__}")
        alpha = _validate_unit("t", t)
        base_m = self.base_material if alpha == 0.0 else (other.base_material if alpha == 1.0 else None)
        data = [[getattr(obj, key) for key in _KNOB_NAMES]
                for obj in (self, other)]
        from ...core.numeric import numeric
        values = numeric(616, [alpha], data, len(_KNOB_NAMES))
        return PrincipledAcousticKnobs(
            **dict(zip(_KNOB_NAMES, map(float, values))),
            base_material=base_m,
        )

    def to_si_material(
        self,
        *,
        name: str = "custom_principled",
        category: str | None = None,
        base: "SIMaterialPrior | str | None" = None,
    ) -> "SIMaterialPrior":
        from .prior import SIMaterialPrior
        return SIMaterialPrior.from_knobs(self, name=name, category=category, base=base)
