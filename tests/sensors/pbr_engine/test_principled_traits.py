"""Knob interpolation, phase transitions and validation."""

from __future__ import annotations

import math

import pytest

from sensetwin.sensors.audio.pbr_engine import (
    PrincipledAcousticKnobs,
    SIMaterialPrior,
    resolve_si_material,
)

def test_lerp_morphs_smoothly():

    pairs = (
        ("open_cell_foam", "steel"),
        ("hardwood", "ceramic"),
        ("water_coffee", "heavy_oil"),
        ("steel", "water_coffee"),
    )
    for a_name, b_name in pairs:
        _check_pair(a_name, b_name)


def _check_pair(a_name, b_name):
    a, b = resolve_si_material(a_name), resolve_si_material(b_name)
    mids = [a.lerp(b, t) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert mids[0].youngs_pa == pytest.approx(a.youngs_pa)
    assert mids[-1].youngs_pa == pytest.approx(b.youngs_pa)
    for m in mids:
        assert math.isfinite(m.youngs_pa) and m.youngs_pa > 0.0
        assert math.isfinite(m.bulk_modulus_pa) and m.bulk_modulus_pa > 0.0
        if m.is_liquid:
            assert m.poisson == 0.5
        else:
            assert 0.0 < m.poisson < 0.5


def _stock_prior_roundtrip():
    glass = resolve_si_material("glass")
    steel = resolve_si_material("steel")
    cork = resolve_si_material("cork")

    assert resolve_si_material(glass.to_knobs()).category == "glass"
    assert resolve_si_material(
        steel.to_knobs()
    ).indentation_hardness_pa == pytest.approx(
        steel.indentation_hardness_pa
    )
    cork_rt = resolve_si_material(cork.to_knobs())
    assert (
        cork_rt.category,
        cork_rt.scrape_strip,
        cork_rt.eta_freq_exp,
    ) == (cork.category, cork.scrape_strip, cork.eta_freq_exp)


def _cork_friction_roundtrip():
    cork = resolve_si_material("cork")

    assert cork.with_knobs(friction=1.0).with_knobs(
        friction=cork.friction
    ).mu_static == pytest.approx(cork.mu_static, rel=1e-11)


def _tiny_viscosity_roundtrip():

    assert (
        PrincipledAcousticKnobs(fluid_viscosity=1e-18)
        .to_si_material()
        .fluid_viscosity
        > 0.0
    )
    assert (
        SIMaterialPrior.from_knobs(
            PrincipledAcousticKnobs(fluid_viscosity=0.5)
        )
        .with_knobs(fluid_viscosity=1e-12)
        .fluid_viscosity
        > 0.0
    )


@pytest.mark.parametrize(
    "roundtrip",
    [
        _stock_prior_roundtrip,
        _cork_friction_roundtrip,
        _tiny_viscosity_roundtrip,
    ],
    ids=["stock-prior", "cork-friction", "tiny-viscosity"],
)
def test_knob_roundtrip_preserves_the_prior(roundtrip):
    """Round trips preserve every original trait."""
    roundtrip()


def _zero_viscosity_dries_to_solid():
    water = resolve_si_material("water_coffee")

    dried_from = SIMaterialPrior.from_knobs(
        water.to_knobs().with_overrides(fluid_viscosity=0.0), base=water
    )
    dried_with = water.with_knobs(fluid_viscosity=0.0)
    assert (
        not dried_from.is_liquid and dried_from.surface_tension_n_m == 0.0
    )
    assert (
        not dried_with.is_liquid and dried_with.surface_tension_n_m == 0.0
    )


def _positive_viscosity_melts_to_liquid():
    steel = resolve_si_material("steel")

    melted = steel.with_knobs(fluid_viscosity=0.5)
    assert (
        melted.is_liquid
        and melted.scrape_strip == ""
        and math.isinf(melted.indentation_hardness_pa)
        and melted.poisson == 0.5
    )


def _lerp_below_half_stays_solid():
    steel = resolve_si_material("steel")
    water = resolve_si_material("water_coffee")

    s49 = steel.lerp(water, 0.49)
    assert (
        not s49.is_liquid
        and s49.viscosity_cst == 0.0
        and s49.surface_tension_n_m == 0.0
    )


@pytest.mark.parametrize(
    "phase",
    [
        _zero_viscosity_dries_to_solid,
        _positive_viscosity_melts_to_liquid,
        _lerp_below_half_stays_solid,
    ],
    ids=["zero-viscosity", "positive-viscosity", "lerp-below-half"],
)
def test_liquid_phase_follows_the_viscosity_knob(phase):
    """Liquid or solid is decided by the viscosity knob wherever it is set."""
    phase()


def _bulk_modulus_at_liquid_boundary():
    steel = resolve_si_material("steel")
    water = resolve_si_material("water_coffee")

    k_lo = steel.lerp(water, 0.499999).bulk_modulus_pa
    k_hi = steel.lerp(water, 0.5).bulk_modulus_pa
    assert k_lo == pytest.approx(k_hi, rel=1e-4)


def _indentation_hardness_across_steel_aluminum():
    steel = resolve_si_material("steel")
    aluminum = resolve_si_material("aluminum")

    h_lo = steel.lerp(aluminum, 0.499).indentation_hardness_pa
    h_hi = steel.lerp(aluminum, 0.501).indentation_hardness_pa
    assert h_lo == pytest.approx(h_hi, rel=0.02)


def _transverse_modulus_across_wood_steel():
    steel = resolve_si_material("steel")
    hardwood = resolve_si_material("hardwood")

    tp_lo = hardwood.lerp(steel, 0.499).contact_modulus_perp_pa
    tp_hi = hardwood.lerp(steel, 0.501).contact_modulus_perp_pa
    assert tp_lo == pytest.approx(tp_hi, rel=0.03)


@pytest.mark.parametrize(
    "trait",
    [
        _bulk_modulus_at_liquid_boundary,
        _indentation_hardness_across_steel_aluminum,
        _transverse_modulus_across_wood_steel,
    ],
    ids=["bulk-modulus", "indentation-hardness", "transverse-modulus"],
)
def test_lerp_trait_is_continuous_across_a_boundary(trait):
    """Derived traits stay continuous across material boundaries."""
    trait()


def test_contact_hardness_raises_broad_face_modulus():
    hardwood = resolve_si_material("hardwood")

    assert (
        hardwood.with_knobs(contact_hardness=0.9).contact_modulus_perp_pa
        > 100.0
        * hardwood.with_knobs(contact_hardness=0.1).contact_modulus_perp_pa
    )


def test_with_knobs_rejects_shell_hollowness():
    steel = resolve_si_material("steel")

    with pytest.raises(ValueError):
        steel.with_knobs(shell_hollowness=0.9)


def test_lerp_rejects_a_non_prior_operand():
    steel = resolve_si_material("steel")

    # Validation: bad lerp operand rejected
    with pytest.raises(TypeError):
        steel.lerp("wood", 1.0)


def test_si_prior_rejects_invalid_material_constants():
    # Validation: invalid SI prior rejected
    with pytest.raises(ValueError):
        SIMaterialPrior(
            "bad",
            "metal",
            1e9,
            1e9,
            0.8,
            1000.0,
            0.01,
            0.0,
            1e-5,
            "sanded_acrylic",
        )
    with pytest.raises(ValueError):
        SIMaterialPrior(
            "bad2",
            "metal",
            1e9,
            1e9,
            0.3,
            0.0,
            0.01,
            0.0,
            1e-5,
            "sanded_acrylic",
        )
