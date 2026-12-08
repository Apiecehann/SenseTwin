"""Knob projection for the SI material prior."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from math import isfinite, isinf, log10, sqrt
import re

from .knob_types import PrincipledAcousticKnobs
from .knobs import (
    _CATEGORY_ETA_EXP,
    _CATEGORY_POISSON,
    _CATEGORY_STRIP,
    _DEFAULT_MU_RATIO,
    _KNOB_LOG_RANGES,
    _KNOB_NAMES,
    _MU_MIN,
    _MU_SPAN,
    _MU_STATIC_MAX,
    _infer_category,
    _inv_knob,
    _validate_unit,
)


class SIMaterialKnobsMixin:
    """Project a material prior to and from knob values."""

    def to_knobs(self, *, shell_hollowness: float = 0.0) -> PrincipledAcousticKnobs:
        """Export this SI material prior into the orthogonal `[0, 1]` Principled knob space."""
        from .catalog import SI_MATERIALS
        return PrincipledAcousticKnobs(
            rigidity=self.rigidity,
            density=self.density,
            internal_damping=self.internal_damping,
            surface_roughness=self.surface_roughness,
            contact_hardness=self.contact_hardness,
            porosity_fibrous=min(1.0, max(0.0, float(self.porosity_fibrous))),
            friction=self.friction,
            fluid_viscosity=self.fluid_viscosity,
            granular_coarseness=self.granular_coarseness,
            fracture_toughness=self.fracture_toughness,
            shell_hollowness=shell_hollowness,
            base_material=self.name if self.name in SI_MATERIALS else None,
        )

    @classmethod
    def from_knobs(
        cls,
        knobs: PrincipledAcousticKnobs,
        *,
        name: str = "custom_principled",
        category: str | None = None,
        base: "SIMaterialPrior | str | None" = None,
    ) -> "SIMaterialPrior":
        """Compile an orthogonal `[0, 1]` `PrincipledAcousticKnobs` vector into SI physics.

        Unified phase contract: `fluid_viscosity > 0` selects the liquid phase (`category="liquid"`,
        `poisson=0.5`, positive surface tension, infinite indentation hardness); `fluid_viscosity == 0`
        selects a solid phase (`category != "liquid"`, `0 <= poisson < 0.5`, zero surface tension).
        """
        from .catalog import resolve_si_material
        if not isinstance(knobs, PrincipledAcousticKnobs):
            raise TypeError(f"Expected PrincipledAcousticKnobs, got {type(knobs).__name__}")
        base_spec = base if base is not None else knobs.base_material
        ref = resolve_si_material(base_spec) if base_spec is not None else None
        is_liq = knobs.fluid_viscosity > 0.0
        if category is not None:
            if category == "liquid" and not is_liq:
                raise ValueError("category='liquid' requires fluid_viscosity > 0")
            if category != "liquid" and is_liq:
                raise ValueError(f"Non-liquid category {category!r} conflicts with fluid_viscosity > 0")
            cat = category
        elif is_liq:
            cat = "liquid"
        elif ref is not None and ref.category != "liquid":
            cat = ref.category
        else:
            cat = _infer_category(knobs)

        c_wave = _inv_knob(knobs.rigidity, *_KNOB_LOG_RANGES["rigidity"])
        rho = _inv_knob(knobs.density, *_KNOB_LOG_RANGES["density"])
        youngs = rho * (c_wave ** 2)
        e_loc = _inv_knob(knobs.contact_hardness, *_KNOB_LOG_RANGES["contact_hardness"])
        eta = _inv_knob(knobs.internal_damping, *_KNOB_LOG_RANGES["internal_damping"])
        rough = _inv_knob(knobs.surface_roughness, *_KNOB_LOG_RANGES["surface_roughness"])
        visc = _inv_knob(knobs.fluid_viscosity, *_KNOB_LOG_RANGES["fluid_viscosity"], zero_means_absent=True)
        grain_r = _inv_knob(knobs.granular_coarseness, *_KNOB_LOG_RANGES["granular_coarseness"], zero_means_absent=True)
        frac_g = _inv_knob(knobs.fracture_toughness, *_KNOB_LOG_RANGES["fracture_toughness"], zero_means_absent=True)
        mu_d = _MU_MIN + _MU_SPAN * knobs.friction
        mu_ratio = (ref.mu_static / max(ref.mu_dynamic, _MU_MIN)) if ref is not None else _DEFAULT_MU_RATIO
        mu_s = min(_MU_STATIC_MAX, max(mu_d, mu_d * mu_ratio))

        if cat == "liquid":
            poisson = 0.5
            surf_t = (ref.surface_tension_n_m if (ref is not None and ref.surface_tension_n_m > 0.0)
                      else max(0.020, 0.072 - 0.045 * knobs.fluid_viscosity))
            eta_exp = 0.0
            strip = ""
            hardness = float("inf")
            trans_ratio = None
        else:
            poisson = ref.poisson if (ref is not None and ref.category == cat) else _CATEGORY_POISSON.get(cat, 0.35)
            surf_t = 0.0
            eta_exp = ref.eta_freq_exp if (ref is not None and ref.category == cat) else _CATEGORY_ETA_EXP.get(cat, 0.0)
            strip = ref.scrape_strip if (ref is not None and ref.category == cat) else _CATEGORY_STRIP.get(cat, "sanded_acrylic")
            hardness = ref.indentation_hardness_pa if (ref is not None and ref.category == cat) else float("inf")
            trans_ratio = (
                ref.transverse_modulus_ratio
                if (ref is not None and ref.category == cat)
                else None
            )

        return cls(
            name=name,
            category=cat,
            youngs_pa=youngs,
            contact_modulus_pa=e_loc,
            poisson=poisson,
            density_kg_m3=rho,
            loss_factor_eta=eta,
            porosity_fibrous=knobs.porosity_fibrous,
            surface_roughness_m=rough,
            scrape_strip=strip,
            eta_freq_exp=eta_exp,
            mu_static=mu_s,
            mu_dynamic=mu_d,
            fracture_energy_j_m2=frac_g,
            viscosity_cst=visc,
            surface_tension_n_m=surf_t,
            grain_radius_m=grain_r,
            indentation_hardness_pa=hardness,
            transverse_modulus_ratio=trans_ratio,
        )

    def with_knobs(self, *, name: str | None = None, **overrides: float) -> "SIMaterialPrior":
        """Return a new SI material with only the specified `[0, 1]` Principled knobs modified orthogonally."""
        if "shell_hollowness" in overrides:
            raise ValueError(
                "shell_hollowness is a geometry aspect-ratio knob, not an intrinsic material field; "
                "apply it via SIMaterialPrior.aspect_ratio_for_hollowness() on BodyGeometrySpec"
            )
        valid = set(_KNOB_NAMES) - {"shell_hollowness"}
        unknown = sorted(set(overrides) - valid)
        if unknown:
            raise ValueError(f"Unknown PrincipledAcousticKnobs fields: {unknown}")
        clean = {k: _validate_unit(k, v) for k, v in overrides.items()}
        if not clean:
            return replace(self, name=name or self.name)

        c_wave = (
            _inv_knob(clean["rigidity"], *_KNOB_LOG_RANGES["rigidity"])
            if "rigidity" in clean else self.wave_speed_m_s
        )
        rho = (
            _inv_knob(clean["density"], *_KNOB_LOG_RANGES["density"])
            if "density" in clean else self.density_kg_m3
        )
        youngs = rho * (c_wave ** 2) if ("rigidity" in clean or "density" in clean) else self.youngs_pa
        e_loc = (
            _inv_knob(clean["contact_hardness"], *_KNOB_LOG_RANGES["contact_hardness"])
            if "contact_hardness" in clean else self.contact_modulus_pa
        )
        eta = (
            _inv_knob(clean["internal_damping"], *_KNOB_LOG_RANGES["internal_damping"])
            if "internal_damping" in clean else self.loss_factor_eta
        )
        rough = (
            _inv_knob(clean["surface_roughness"], *_KNOB_LOG_RANGES["surface_roughness"])
            if "surface_roughness" in clean else self.surface_roughness_m
        )
        phi = clean["porosity_fibrous"] if "porosity_fibrous" in clean else self.porosity_fibrous
        if "friction" in clean:
            mu_d = _MU_MIN + _MU_SPAN * clean["friction"]
            ratio = self.mu_static / max(self.mu_dynamic, _MU_MIN)
            mu_s = min(_MU_STATIC_MAX, max(mu_d, mu_d * ratio))
        else:
            mu_d, mu_s = self.mu_dynamic, self.mu_static
        visc = (
            _inv_knob(clean["fluid_viscosity"], *_KNOB_LOG_RANGES["fluid_viscosity"], zero_means_absent=True)
            if "fluid_viscosity" in clean else self.viscosity_cst
        )
        grain_r = (
            _inv_knob(clean["granular_coarseness"], *_KNOB_LOG_RANGES["granular_coarseness"], zero_means_absent=True)
            if "granular_coarseness" in clean else self.grain_radius_m
        )
        frac_g = (
            _inv_knob(clean["fracture_toughness"], *_KNOB_LOG_RANGES["fracture_toughness"], zero_means_absent=True)
            if "fracture_toughness" in clean else self.fracture_energy_j_m2
        )
        cat = self.category
        poisson = self.poisson
        surf_t = self.surface_tension_n_m
        eta_exp = self.eta_freq_exp
        strip = self.scrape_strip
        hardness = self.indentation_hardness_pa
        trans_ratio = self.transverse_modulus_ratio
        if "contact_hardness" in clean and self.category == "wood" and trans_ratio is None:
            # Preserve the stock wood transverse calibration ratio so editing contact_hardness
            # scales contact_modulus_perp_pa monotonically across the full [0, 1] range.
            trans_ratio = self.contact_modulus_perp_pa / self.contact_modulus_pa
        if "fluid_viscosity" in clean:
            if visc > 0.0:
                cat = "liquid"
                poisson = 0.5
                surf_t = surf_t if surf_t > 0.0 else max(0.020, 0.072 - 0.045 * clean["fluid_viscosity"])
                eta_exp = 0.0
                strip = ""
                hardness = float("inf")
                trans_ratio = None
            elif cat == "liquid":
                cat = _infer_category(self.to_knobs().with_overrides(**clean))
                poisson = _CATEGORY_POISSON.get(cat, 0.35)
                surf_t = 0.0
                eta_exp = _CATEGORY_ETA_EXP.get(cat, 0.0)
                strip = _CATEGORY_STRIP.get(cat, "sanded_acrylic")
                hardness = float("inf")
                trans_ratio = None

        return replace(
            self,
            name=name or f"{self.name}_edited",
            category=cat,
            youngs_pa=youngs,
            contact_modulus_pa=e_loc,
            poisson=poisson,
            density_kg_m3=rho,
            loss_factor_eta=eta,
            porosity_fibrous=phi,
            surface_roughness_m=rough,
            scrape_strip=strip,
            eta_freq_exp=eta_exp,
            mu_static=mu_s,
            mu_dynamic=mu_d,
            fracture_energy_j_m2=frac_g,
            viscosity_cst=visc,
            surface_tension_n_m=surf_t,
            grain_radius_m=grain_r,
            indentation_hardness_pa=hardness,
            transverse_modulus_ratio=trans_ratio,
        )
