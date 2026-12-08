"""Knob projection for the SI material prior."""
from __future__ import annotations

from dataclasses import replace

from .knob_projection import (
    _base_values,
    _liquid_phase,
    _override_phase,
    _override_values,
    _resolve_category,
    _solid_phase,
    _validated_overrides,
)
from .knob_types import PrincipledAcousticKnobs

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
            raise TypeError(
                f"Expected PrincipledAcousticKnobs, got {type(knobs).__name__}"
            )
        base_spec = base if base is not None else knobs.base_material
        ref = resolve_si_material(base_spec) if base_spec is not None else None
        cat = _resolve_category(knobs, category, ref)
        values = _base_values(knobs, ref)
        if cat == "liquid":
            phase = _liquid_phase(ref, knobs)
        else:
            phase = _solid_phase(ref, cat)
        return cls(
            name=name,
            category=phase.category,
            youngs_pa=values.youngs,
            contact_modulus_pa=values.contact_modulus,
            poisson=phase.poisson,
            density_kg_m3=values.rho,
            loss_factor_eta=values.eta,
            porosity_fibrous=knobs.porosity_fibrous,
            surface_roughness_m=values.roughness,
            scrape_strip=phase.strip,
            eta_freq_exp=phase.eta_exp,
            mu_static=values.mu_static,
            mu_dynamic=values.mu_dynamic,
            fracture_energy_j_m2=values.fracture_energy,
            viscosity_cst=values.viscosity,
            surface_tension_n_m=phase.surface_tension,
            grain_radius_m=values.grain_radius,
            indentation_hardness_pa=phase.hardness,
            transverse_modulus_ratio=phase.transverse_ratio,
        )

    def with_knobs(self, *, name: str | None = None, **overrides: float) -> "SIMaterialPrior":
        """Return a new SI material with only the specified `[0, 1]` Principled knobs modified orthogonally."""
        clean = _validated_overrides(overrides)
        if not clean:
            return replace(self, name=name or self.name)
        values = _override_values(self, clean)
        phase = _override_phase(self, clean, values)
        phi = clean.get("porosity_fibrous", self.porosity_fibrous)
        return replace(
            self,
            name=name or f"{self.name}_edited",
            category=phase.category,
            youngs_pa=values.youngs,
            contact_modulus_pa=values.contact_modulus,
            poisson=phase.poisson,
            density_kg_m3=values.rho,
            loss_factor_eta=values.eta,
            porosity_fibrous=phi,
            surface_roughness_m=values.roughness,
            scrape_strip=phase.strip,
            eta_freq_exp=phase.eta_exp,
            mu_static=values.mu_static,
            mu_dynamic=values.mu_dynamic,
            fracture_energy_j_m2=values.fracture_energy,
            viscosity_cst=values.viscosity,
            surface_tension_n_m=phase.surface_tension,
            grain_radius_m=values.grain_radius,
            indentation_hardness_pa=phase.hardness,
            transverse_modulus_ratio=phase.transverse_ratio,
        )
