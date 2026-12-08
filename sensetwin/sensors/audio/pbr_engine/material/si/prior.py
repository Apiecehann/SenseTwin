"""SI material prior with derived elastic and friction fields."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from math import isfinite, isinf, log10, sqrt
import re

from .prior_knobs import SIMaterialKnobsMixin
from .knobs import (
    _HOLLOWNESS_DECADE_SPAN,
    _KNOB_LOG_RANGES,
    _MU_MIN,
    _MU_SPAN,
    _OPTIONAL_POS_FLOOR,
    _knob,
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
    @property
    def contact_modulus_perp_pa(self):
        """Transverse indentation modulus for a broad face of wood stock."""
        if self.transverse_modulus_ratio is not None:
            return self.contact_modulus_pa * self.transverse_modulus_ratio
        return self.youngs_pa * (1.6 / 12.) if self.category == "wood" else self.contact_modulus_pa
    @property
    def is_liquid(self) -> bool:
        return self.category == "liquid"
    @property
    def bulk_modulus_pa(self) -> float:
        """Bulk modulus K in Pa (liquids store K directly in youngs_pa)."""
        if self.is_liquid:
            return self.youngs_pa
        denom = max(3.0 * (1.0 - 2.0 * self.poisson), 1.0e-9)
        return self.youngs_pa / denom
    @property
    def wave_speed_m_s(self):
        return sqrt(self.youngs_pa / self.density_kg_m3)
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
        return min(1.0, max(0.0, (self.mu_dynamic - _MU_MIN) / _MU_SPAN)) if isfinite(self.mu_dynamic) else 0.0
    @property
    def shell_hollowness(self):
        """Intrinsic swatch is solid. Bind the dimensionless h/L when geometry is known."""
        return self.hollowness_for_aspect_ratio(1.0)
    @staticmethod
    def hollowness_for_aspect_ratio(h_over_length: float):
        if not isfinite(h_over_length) or h_over_length <= 0.0:
            raise ValueError(f"Aspect ratio must be finite and positive, got {h_over_length!r}")
        return min(1.0, max(0.0, -log10(h_over_length) / _HOLLOWNESS_DECADE_SPAN))
    @staticmethod
    def aspect_ratio_for_hollowness(hollowness: float) -> float:
        h = _validate_unit("shell_hollowness", hollowness)
        return 10.0 ** (-_HOLLOWNESS_DECADE_SPAN * h)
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
        if cat == "liquid":
            poisson = 0.5
            surf_t = (1.0 - alpha) * self.surface_tension_n_m + alpha * other.surface_tension_n_m
            if surf_t <= 0.0:
                surf_t = max(0.020, 0.072 - 0.045 * blended_knobs.fluid_viscosity)
            eta_exp = 0.0
            hardness = float("inf")
            trans_ratio = None
            youngs = out.youngs_pa
            if cross_phase:
                # Match bulk modulus K smoothly across solid <-> liquid boundary.
                k_a, k_b = self.bulk_modulus_pa, other.bulk_modulus_pa
                youngs = (k_a ** (1.0 - alpha)) * (k_b ** alpha)
        else:
            raw_nu = (1.0 - alpha) * self.poisson + alpha * other.poisson
            poisson = min(0.5 - 1.0e-6, raw_nu) if cross_phase else raw_nu
            surf_t = 0.0
            eta_exp = (1.0 - alpha) * self.eta_freq_exp + alpha * other.eta_freq_exp
            # Interpolate yield compliance (1 / H) continuously so finite <-> +inf hardness never jumps.
            comp_a = 0.0 if isinf(self.indentation_hardness_pa) else (1.0 / self.indentation_hardness_pa)
            comp_b = 0.0 if isinf(other.indentation_hardness_pa) else (1.0 / other.indentation_hardness_pa)
            comp = (1.0 - alpha) * comp_a + alpha * comp_b
            hardness = (1.0 / comp) if comp > 0.0 else float("inf")
            # Interpolate transverse contact ratio continuously across wood <-> isotropic boundaries.
            tr_a = self.contact_modulus_perp_pa / self.contact_modulus_pa
            tr_b = other.contact_modulus_perp_pa / other.contact_modulus_pa
            trans_ratio = (1.0 - alpha) * tr_a + alpha * tr_b
            youngs = out.youngs_pa
            if cross_phase:
                k_a, k_b = self.bulk_modulus_pa, other.bulk_modulus_pa
                k_blend = (k_a ** (1.0 - alpha)) * (k_b ** alpha)
                youngs = k_blend * 3.0 * (1.0 - 2.0 * poisson)

        mu_s = (1.0 - alpha) * self.mu_static + alpha * other.mu_static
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
