"""Acoustic knob encoding, round trips and orthogonality."""

from __future__ import annotations

import numpy as np
import pytest

import sensetwin.sensors.audio.pbr_engine as pbr_engine
from sensetwin.sensors.audio.pbr_engine import (
    SI_MATERIALS,
    PrincipledAcousticKnobs,
    SIMaterialPrior,
    resolve_si_material,
)

def test_top_level_exports_match_the_facade():
    assert pbr_engine.PrincipledAcousticKnobs is PrincipledAcousticKnobs
    assert pbr_engine.SIMaterialPrior is SIMaterialPrior
    assert pbr_engine.SI_MATERIALS is SI_MATERIALS
    assert pbr_engine.resolve_si_material is resolve_si_material


def test_resolve_passes_through_knobs_and_priors():
    knobs = PrincipledAcousticKnobs(
        rigidity=0.8, density=0.6, internal_damping=0.2
    )
    mat = resolve_si_material(knobs)
    assert isinstance(mat, SIMaterialPrior)
    assert resolve_si_material(mat) is mat
    assert (
        knobs.to_dict()
        == PrincipledAcousticKnobs.from_dict(knobs.to_dict()).to_dict()
    )


def _stock_priors():
    """Every stock prior paired with the knob encoding it produces."""
    return [(prior, prior.to_knobs()) for prior in SI_MATERIALS.values()]


def test_stock_priors_stay_unsaturated():
    assert len(SI_MATERIALS) == 48
    for prior, k in _stock_priors():
        for field_name in (
            "rigidity",
            "density",
            "internal_damping",
            "surface_roughness",
            "contact_hardness",
            "friction",
        ):
            val = getattr(k, field_name)
            assert 0.0 < val < 1.0, (
                f"{prior.name}.{field_name} saturated at {val}"
            )
        assert 0.0 <= k.porosity_fibrous <= 1.0

        _optional(prior.viscosity_cst, k.fluid_viscosity)
        _optional(prior.grain_radius_m, k.granular_coarseness)
        _optional(prior.fracture_energy_j_m2, k.fracture_toughness)


def _optional(physical, encoded):
    if physical > 0:
        assert 0.0 < encoded < 1.0
    else:
        assert encoded == 0.0


def test_stock_priors_roundtrip_exactly():
    for prior, k in _stock_priors():
        rebuilt = SIMaterialPrior.from_knobs(
            k, name=prior.name, category=prior.category, base=prior
        )
        assert rebuilt.youngs_pa == pytest.approx(
            prior.youngs_pa, rel=1e-11
        )
        assert rebuilt.contact_modulus_pa == pytest.approx(
            prior.contact_modulus_pa, rel=1e-11
        )
        assert rebuilt.density_kg_m3 == pytest.approx(
            prior.density_kg_m3, rel=1e-11
        )
        assert rebuilt.loss_factor_eta == pytest.approx(
            prior.loss_factor_eta, rel=1e-11
        )
        assert rebuilt.porosity_fibrous == pytest.approx(
            prior.porosity_fibrous, abs=1e-12
        )
        assert rebuilt.surface_roughness_m == pytest.approx(
            prior.surface_roughness_m, rel=1e-11
        )
        assert rebuilt.mu_dynamic == pytest.approx(
            prior.mu_dynamic, rel=1e-11
        )
        assert rebuilt.mu_static == pytest.approx(
            prior.mu_static, rel=1e-11
        )
        assert rebuilt.viscosity_cst == pytest.approx(
            prior.viscosity_cst, rel=1e-11, abs=1e-12
        )
        assert rebuilt.grain_radius_m == pytest.approx(
            prior.grain_radius_m, rel=1e-11, abs=1e-12
        )
        assert rebuilt.fracture_energy_j_m2 == pytest.approx(
            prior.fracture_energy_j_m2, rel=1e-11, abs=1e-12
        )
        assert rebuilt.wave_speed_m_s == pytest.approx(
            prior.wave_speed_m_s, rel=1e-11
        )
        assert rebuilt.bulk_modulus_pa == pytest.approx(
            prior.bulk_modulus_pa, rel=1e-11
        )


def test_random_knobs_roundtrip_exactly():
    def optional():
        return 0.0 if rng.random() < 0.6 else float(rng.uniform(1e-4, 1.0))

    rng = np.random.default_rng(2026)
    for _ in range(100):
        raw = {
            "rigidity": float(rng.uniform(0.0, 1.0)),
            "density": float(rng.uniform(0.0, 1.0)),
            "internal_damping": float(rng.uniform(0.0, 1.0)),
            "surface_roughness": float(rng.uniform(0.0, 1.0)),
            "contact_hardness": float(rng.uniform(0.0, 1.0)),
            "porosity_fibrous": float(rng.uniform(0.0, 1.0)),
            "friction": float(rng.uniform(0.0, 1.0)),
            "fluid_viscosity": optional(),
            "granular_coarseness": optional(),
            "fracture_toughness": optional(),
            "shell_hollowness": float(rng.uniform(0.0, 1.0)),
        }
        k = PrincipledAcousticKnobs(**raw)
        mat = k.to_si_material()
        k2 = mat.to_knobs(
            shell_hollowness=SIMaterialPrior.hollowness_for_aspect_ratio(
                SIMaterialPrior.aspect_ratio_for_hollowness(
                    k.shell_hollowness
                )
            )
        )
        for field_name, orig in raw.items():
            assert getattr(k2, field_name) == pytest.approx(
                orig, abs=1e-11
            ), field_name


def test_knobs_reject_invalid_values():

    with pytest.raises(ValueError):
        PrincipledAcousticKnobs(rigidity=-0.01)
    with pytest.raises(ValueError):
        PrincipledAcousticKnobs(density=1.01)
    with pytest.raises(ValueError):
        PrincipledAcousticKnobs(internal_damping=float("nan"))
    with pytest.raises(ValueError):
        PrincipledAcousticKnobs.from_dict({"not_a_knob": 0.5})
    with pytest.raises(ValueError):
        resolve_si_material("steel").with_knobs(bogus=0.5)
    with pytest.raises(ValueError):
        resolve_si_material("steel").lerp(
            resolve_si_material("hardwood"), 1.5
        )


def test_knobs_are_orthogonal():
    steel = resolve_si_material("steel")

    stiffer = steel.with_knobs(rigidity=0.92)
    assert stiffer.wave_speed_m_s > steel.wave_speed_m_s
    assert stiffer.density_kg_m3 == steel.density_kg_m3
    assert stiffer.loss_factor_eta == steel.loss_factor_eta
    assert stiffer.contact_modulus_pa == steel.contact_modulus_pa
    assert stiffer.surface_roughness_m == steel.surface_roughness_m
    assert stiffer.mu_dynamic == steel.mu_dynamic
    assert stiffer.mu_static == steel.mu_static

    lighter = steel.with_knobs(density=0.35)
    assert lighter.density_kg_m3 < steel.density_kg_m3
    assert lighter.wave_speed_m_s == pytest.approx(
        steel.wave_speed_m_s, rel=1e-12
    )
    assert lighter.loss_factor_eta == steel.loss_factor_eta
    assert lighter.contact_modulus_pa == steel.contact_modulus_pa

    damped = steel.with_knobs(internal_damping=0.70)
    assert damped.loss_factor_eta > steel.loss_factor_eta
    assert damped.youngs_pa == steel.youngs_pa
    assert damped.density_kg_m3 == steel.density_kg_m3
    assert damped.contact_modulus_pa == steel.contact_modulus_pa

    soft_skin = steel.with_knobs(contact_hardness=0.20)
    assert soft_skin.contact_modulus_pa < steel.contact_modulus_pa
    assert soft_skin.youngs_pa == steel.youngs_pa
    assert soft_skin.density_kg_m3 == steel.density_kg_m3
