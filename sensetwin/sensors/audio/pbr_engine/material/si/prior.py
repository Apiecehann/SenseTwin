"""SI material prior with derived elastic and friction fields."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from math import isfinite, isinf
from functools import cached_property
import re

from .prior_knobs import SIMaterialKnobsMixin
from .knobs import (
    _HOLLOWNESS_DECADE_SPAN,
    _KNOB_LOG_RANGES,
    _MU_MIN,
    _MU_SPAN,
    _OPTIONAL_POS_FLOOR,
    _knob,
    _inv_knob,
    _knob_optional,
    _validate_unit,
)


@dataclass(frozen=True)
class SIMaterialPrior(SIMaterialKnobsMixin):
    name: str
    category: str
    youngs_pa: float
    contact_modulus_pa: float
    poisson: float
    density_kg_m3: float
    loss_factor_eta: float
    porosity_fibrous: float
    surface_roughness_m: float
    scrape_strip: str
    eta_freq_exp: float = 0.0
    mu_static: float = 0.42
    mu_dynamic: float = 0.32
    fracture_energy_j_m2: float = 0.0
    viscosity_cst: float = 0.0
    surface_tension_n_m: float = 0.0
    grain_radius_m: float = 0.0
    indentation_hardness_pa: float = float("inf")
    transverse_modulus_ratio: float | None = field(default=None, repr=False, compare=False)
    def __post_init__(self) -> None:
        for fname in ("youngs_pa", "contact_modulus_pa", "density_kg_m3", "loss_factor_eta", "surface_roughness_m"):
            v = float(getattr(self, fname))
            if not isfinite(v) or v <= 0.0:
                raise ValueError(f"SIMaterialPrior.{fname} must be positive and finite, got {v!r}")
        for fname in ("eta_freq_exp", "fracture_energy_j_m2", "viscosity_cst", "surface_tension_n_m", "grain_radius_m"):
            v = float(getattr(self, fname))
            if not isfinite(v) or v < 0.0:
                raise ValueError(f"SIMaterialPrior.{fname} must be finite and non-negative, got {v!r}")
        phi = float(self.porosity_fibrous)
        if not isfinite(phi) or phi < 0.0 or phi > 1.0:
            raise ValueError(f"SIMaterialPrior.porosity_fibrous must be in [0, 1], got {phi!r}")
        mu_d, mu_s = float(self.mu_dynamic), float(self.mu_static)
        if not (isfinite(mu_d) and isfinite(mu_s)) or mu_d < 0.0 or mu_s < mu_d or mu_s > 2.5:
            raise ValueError(f"SIMaterialPrior friction must satisfy 0 <= mu_dynamic <= mu_static <= 2.5, got ({mu_d!r}, {mu_s!r})")
        nu = float(self.poisson)
        if self.category == "liquid":
            if not isfinite(nu) or nu != 0.5:
                raise ValueError(f"Liquid SIMaterialPrior requires poisson == 0.5, got {nu!r}")
        else:
            if not isfinite(nu) or nu < 0.0 or nu >= 0.5:
                raise ValueError(f"Solid SIMaterialPrior requires 0 <= poisson < 0.5, got {nu!r}")
        h_ind = float(self.indentation_hardness_pa)
        if not ((isinf(h_ind) and h_ind > 0.0) or (isfinite(h_ind) and h_ind > 0.0)):
            raise ValueError(f"SIMaterialPrior.indentation_hardness_pa must be > 0 or +inf, got {h_ind!r}")
        if self.transverse_modulus_ratio is not None:
            tr = float(self.transverse_modulus_ratio)
            if not isfinite(tr) or tr <= 0.0:
                raise ValueError(f"SIMaterialPrior.transverse_modulus_ratio must be positive finite, got {tr!r}")

    @cached_property
    def _elastic(self):
        params = [self.category == "wood", self.is_liquid, _MU_MIN, _MU_SPAN]
        data = [self.youngs_pa, self.contact_modulus_pa,
                self.transverse_modulus_ratio or 0., self.poisson,
                self.density_kg_m3, self.mu_dynamic]
        from ...core.numeric import numeric
        return tuple(map(float, numeric(615, params, data, 5)))

    @property
    def contact_modulus_perp_pa(self):
        return self._elastic[0]

    @property
    def is_liquid(self) -> bool:
        return self.category == "liquid"
    @property
    def bulk_modulus_pa(self) -> float:
        """Bulk modulus K in Pa (liquids store K directly in youngs_pa)."""
        return self._elastic[1]
    @property
    def wave_speed_m_s(self):
        return self._elastic[2]
    @property
    def rigidity(self):
        return _knob(self.wave_speed_m_s, *_KNOB_LOG_RANGES["rigidity"])
    @property
    def density(self):
        return _knob(self.density_kg_m3, *_KNOB_LOG_RANGES["density"])
    @property
    def internal_damping(self):
        return _knob(self.loss_factor_eta, *_KNOB_LOG_RANGES["internal_damping"])
    @property
    def surface_roughness(self):
        return _knob(self.surface_roughness_m, *_KNOB_LOG_RANGES["surface_roughness"])
    @property
    def contact_hardness(self):
        return _knob(self.contact_modulus_pa, *_KNOB_LOG_RANGES["contact_hardness"])
    @property
    def friction(self):
        return self._elastic[3]
    @property
    def shell_hollowness(self):
        """Intrinsic swatch is solid. Bind the dimensionless h/L when geometry is known."""
        return self.hollowness_for_aspect_ratio(1.0)
    @staticmethod
    def hollowness_for_aspect_ratio(h_over_length: float):
        if not isfinite(h_over_length) or h_over_length <= 0.0:
            raise ValueError(f"Aspect ratio must be finite and positive, got {h_over_length!r}")
        return _knob(h_over_length, 0., -_HOLLOWNESS_DECADE_SPAN)
    @staticmethod
    def aspect_ratio_for_hollowness(hollowness: float) -> float:
        h = _validate_unit("shell_hollowness", hollowness)
        return _inv_knob(h, 0., -_HOLLOWNESS_DECADE_SPAN)
    @property
    def fluid_viscosity(self):
        return _knob_optional(self.viscosity_cst, *_KNOB_LOG_RANGES["fluid_viscosity"])
    @property
    def granular_coarseness(self):
        return _knob_optional(self.grain_radius_m, *_KNOB_LOG_RANGES["granular_coarseness"])
    @property
    def fracture_toughness(self):
        return _knob_optional(self.fracture_energy_j_m2, *_KNOB_LOG_RANGES["fracture_toughness"])
    def lerp(self, other: "SIMaterialPrior", t: float, *, name: str | None = None) -> "SIMaterialPrior":
        """Perceptually smooth (log-SI) interpolation between two valid SI materials."""
        if not isinstance(other, SIMaterialPrior):
            raise TypeError(f"Expected SIMaterialPrior, got {type(other).__name__}")
        alpha = _validate_unit("t", t)
        if alpha == 0.0:
            return replace(self, name=name) if name else self
        if alpha == 1.0:
            return replace(other, name=name) if name else other
        blended_knobs = self.to_knobs().lerp(other.to_knobs(), alpha)
        cross_phase = self.is_liquid != other.is_liquid
        if cross_phase:
            # Unified phase contract: solid for alpha < 0.5, liquid for alpha >= 0.5,
            # with continuous bulk modulus K across the phase boundary.
            if alpha < 0.5:
                blended_knobs = blended_knobs.with_overrides(fluid_viscosity=0.0)
                cat = self.category if not self.is_liquid else other.category
            else:
                if blended_knobs.fluid_viscosity == 0.0:
                    blended_knobs = blended_knobs.with_overrides(fluid_viscosity=_OPTIONAL_POS_FLOOR)
                cat = "liquid"
        else:
            cat = self.category if alpha < 0.5 else other.category

        base = self if alpha < 0.5 else other
        out = SIMaterialPrior.from_knobs(
            blended_knobs,
            name=name or f"lerp({self.name},{other.name},{alpha:.2f})",
            category=cat,
            base=base if base.category == cat else None,
        )
        params = [alpha, cat == "liquid", cross_phase,
                  blended_knobs.fluid_viscosity, out.youngs_pa]
        data = [self._blend_input(), other._blend_input()]
        from ...core.numeric import numeric
        values = numeric(617, params, data, 7)
        poisson, surf_t, eta_exp, hard, ratio, mu_s, youngs = map(
            float, values)
        hardness = hard or float("inf")
        trans_ratio = ratio or None
        return replace(
            out,
            youngs_pa=youngs,
            poisson=poisson,
            eta_freq_exp=eta_exp,
            mu_static=max(out.mu_dynamic, mu_s),
            surface_tension_n_m=surf_t,
            indentation_hardness_pa=hardness,
            transverse_modulus_ratio=trans_ratio,
        )

    def _blend_input(self):
        hard = self.indentation_hardness_pa
        return [self.poisson, self.surface_tension_n_m, self.eta_freq_exp,
                0. if isinf(hard) else hard, self._elastic[4], self.mu_static,
                self.bulk_modulus_pa]
