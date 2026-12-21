"""Passivity, contact compliance and impulse laws."""

from dataclasses import replace
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.contact import (
    _hc_b_from_restitution,
    _restitution_from_hc_b,
    compute_two_body_contact_law,
    hertz_duration,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material


def test_damped_impact_plan_stays_passive():
    # Aluminum plate (0.4x0.2x0.002 m, 0.432 kg) at 1 m/s, scale=0.01.
    al = resolve_si_material("aluminum")
    plate = BodyGeometrySpec(
        al.name, "flat_plate", 0.432, (0.4, 0.2, 0.002), 0.002, "free"
    )
    sphere = BodyGeometrySpec(
        al.name, "solid_sphere", 0.1, (0.02, 0.02, 0.02), is_static=True
    )
    plan = compile_two_body_impact_plan(
        al,
        al,
        plate,
        sphere,
        [ImpactEvent(0.01, 1.0, energy_j=0.216)],
        pair_damping_scale=0.01,
    )
    bk = plan.body_a
    # H3 derives damping from the far-field mean, not receiver pressure.
    # Recover the radiated share from total minus independent structural loss.
    gamma = np.log(1000.0) / bk.rt60_s
    damping = 2.0 * bk.mass_kg * gamma
    structural_eta = (
        al.loss_factor_eta
        * (np.maximum(bk.frequency_hz, 1.0) / 250.0) ** al.eta_freq_exp
    )
    structural = 2.0 * math.pi * bk.frequency_hz * bk.mass_kg * structural_eta
    r_eff = damping - structural
    assert np.all(r_eff >= 0.0)
    assert np.all(r_eff <= damping * (1.0 + 1.0e-12))
    # Bound radiation by the impulsive kinetic energy.
    e_in = 0.216
    j_max = 2.0 * plan.contacts[0].mass_eff_kg * plan.contacts[0].velocity_m_s
    e_mode_0 = (
        0.5 * (j_max**2) * (bk.per_event_pickup_gains[0] ** 2) / bk.mass_kg
    )
    e_rad_upper = float(np.sum(e_mode_0 * (r_eff / damping)))
    assert e_rad_upper <= e_in * (1.0 + 1.0e-9)


def test_pair_damping_scale_reaches_seated_bank():
    wood = resolve_si_material("hardwood")
    blk_a = BodyGeometrySpec(
        wood.name,
        "solid_block",
        0.2,
        (0.08, 0.06, 0.04),
        support_boundary="free",
    )
    blk_b = BodyGeometrySpec(
        wood.name,
        "solid_block",
        0.2,
        (0.08, 0.06, 0.04),
        support_boundary="table_resting",
    )
    table = BodyGeometrySpec(wood.name, "flat_table", 20.0, (1.0, 0.6, 0.04))
    p1 = compile_two_body_impact_plan(
        wood,
        wood,
        blk_a,
        blk_b,
        [ImpactEvent(0.01, 0.5, a_on_support=True)],
        table,
        pair_damping_scale=1.0,
    )
    p2 = compile_two_body_impact_plan(
        wood,
        wood,
        blk_a,
        blk_b,
        [ImpactEvent(0.01, 0.5, a_on_support=True)],
        table,
        pair_damping_scale=2.0,
    )
    non_tbl = np.array(p1.body_a.labels) != "table"
    assert float(np.mean(p2.body_a.rt60_s[non_tbl])) < 0.7 * float(
        np.mean(p1.body_a.rt60_s[non_tbl])
    )


def test_two_bank_mobility_meets_reduced_mass_bound():
    # The fixed block cannot translate, but both blocks deform.
    wood = resolve_si_material("hardwood")
    a = BodyGeometrySpec(wood.name, "solid_block", 0.16, (1.0, 0.025, 0.01))
    b = replace(a, is_static=True)
    plan = compile_two_body_impact_plan(
        wood, wood, a, b, [ImpactEvent(0.01, 1.0)]
    )
    (contact,) = plan.contacts
    mass, speed = contact.mass_eff_kg, contact.velocity_m_s
    assert mass == pytest.approx(a.mass_kg)
    mobility = sum(
        np.sum(bank.per_event_pickup_gains[0] ** 2 / bank.mass_kg)
        for bank in (plan.body_a, plan.body_b)
    )
    # A rigid rebound impulse would overdraw this pair. The rising modal
    # velocity also contributes to reversal of the relative velocity.
    assert 4 * mass * mobility > 1.0
    impulse = 2 * contact.pulse_mass_kg * speed
    outgoing = speed - impulse / mass
    assert outgoing - impulse * mobility == pytest.approx(-speed)
    modal = 0.5 * impulse**2 * mobility
    incident = 0.5 * mass * speed**2
    assert 0.0 < modal <= incident
    assert modal + 0.5 * mass * outgoing**2 == pytest.approx(incident)


def test_coincident_strikes_coalesce_into_one_contact():
    wood = resolve_si_material("hardwood")
    a = BodyGeometrySpec(wood.name, "solid_block", 0.16, (1.0, 0.025, 0.01))
    b = BodyGeometrySpec(
        wood.name, "solid_block", 0.16, (1.0, 0.025, 0.01), is_static=True
    )
    ev = ImpactEvent(0.02, 0.5, energy_j=0.01)
    plan_coinc = compile_two_body_impact_plan(
        wood, wood, a, b, [ev, ev, ev, ev]
    )
    assert len(plan_coinc.contacts) == 1
    c0 = plan_coinc.contacts[0]
    assert 0.5 * c0.mass_eff_kg * (c0.velocity_m_s**2) == pytest.approx(0.04)


def test_bonded_compliance_balances_impact_work():
    # The bonded law must conserve work even at 0.1 micrometre.
    steel = resolve_si_material("steel")
    mat = resolve_si_material("woven_textile_mat")
    ball = BodyGeometrySpec(
        steel.name, "solid_sphere", 0.1, (0.02, 0.02, 0.02)
    )
    for h in (1.0e-6, 1.0e-7):
        pad = BodyGeometrySpec(
            mat.name,
            "porous_mat",
            0.05,
            (0.2, 0.2, h),
            h,
            "table_resting",
            is_static=True,
        )
        law = compute_two_body_contact_law(steel, mat, ball, pad, 1.0, 0.1)
        work = 0.5 * 0.1 * 1.0**2
        delta = (1.25 * 0.1 * 1.0**2 / law.k_hertz) ** 0.4
        k_bare = 4.0 / 3.0 * law.e_star_pa * math.sqrt(0.02)
        mod = (
            mat.contact_modulus_pa
            * (1 - mat.poisson)
            / ((1 + mat.poisson) * (1 - 2 * mat.poisson))
        )
        base = math.pi * mod * 0.02 / h
        w_check = 0.4 * k_bare * (delta**2.5) + base * (delta**3) / 3.0
        assert abs(w_check - work) / work < 1.0e-9


def test_series_compliance_matches_turning_force():
    steel = resolve_si_material("steel")
    ball = BodyGeometrySpec(
        steel.name, "solid_sphere", 0.1, (0.02, 0.02, 0.02)
    )
    bare = compute_two_body_contact_law(steel, steel, ball, ball, 1.0, 0.05)
    d_h = (1.25 * 0.05 * 1.0**2 / bare.k_hertz) ** 0.4
    c_ser = 1.0 / (bare.k_hertz * math.sqrt(d_h))
    ser = compute_two_body_contact_law(
        steel, steel, ball, ball, 1.0, 0.05, local_flex_compliance_m_n=c_ser
    )
    # Exact u from u^2.5 + 1.25*u^3 = 1 is u = 0.7461024...
    u_exact = 0.74610243
    f_exact = bare.k_hertz * ((u_exact * d_h) ** 1.5)
    d_ser = (1.25 * 0.05 * 1.0**2 / ser.k_hertz) ** 0.4
    f_ser = ser.k_hertz * (d_ser**1.5)
    assert f_ser == pytest.approx(f_exact, rel=1.0e-6)


def test_hunt_crossley_inversion_is_exact():
    assert _restitution_from_hc_b(1.5) == pytest.approx(0.487741, rel=1.0e-5)
    for e_tgt in (0.05, 0.25, 0.5, 0.85, 0.99):
        b = _hc_b_from_restitution(e_tgt)
        assert _restitution_from_hc_b(b) == pytest.approx(e_tgt, rel=1.0e-7)


def test_skin_pressure_stays_under_compliance_bound():
    # Full compliance gives the maximum skin pressure.
    rub = resolve_si_material("elastic_rubber")
    wood = resolve_si_material("hardwood")
    sph = BodyGeometrySpec(
        rub.name, "solid_sphere", 0.08, (0.025, 0.025, 0.025)
    )
    plt = BodyGeometrySpec(
        wood.name,
        "flat_plate",
        0.5,
        (0.3, 0.2, 0.018),
        0.018,
        "table_resting",
        face_indentation=True,
    )
    plan = compile_two_body_impact_plan(
        rub, wood, sph, plt, [ImpactEvent(0.01, 1.0)], resolved_geometry=True
    )
    c0 = plan.contacts[0]
    ind = (1.25 * c0.mass_eff_kg * c0.velocity_m_s**2 / c0.law.k_hertz) ** 0.4
    f_pk = c0.law.k_hertz * (ind**1.5)
    r_p = (3.0 * f_pk * 0.025 / (4.0 * c0.law.e_star_pa)) ** (1.0 / 3.0)
    skin_max = (
        RHO_AIR * sph.radius_m * min(sph.radius_m, r_p) / (2.0 * sph.mass_kg)
    )
    assert 0.0 < c0.skin_pa_per_n <= skin_max * (1.0 + 1.0e-9)


def test_free_spheres_cancel_the_leading_dipole():
    rub = resolve_si_material("elastic_rubber")
    s_small = BodyGeometrySpec(
        rub.name, "solid_sphere", 0.001, (0.003, 0.003, 0.003)
    )
    s_fixed = BodyGeometrySpec(
        rub.name, "solid_sphere", 0.001, (0.003, 0.003, 0.003), is_static=True
    )
    p_both_free = compile_two_body_impact_plan(
        rub, rub, s_small, s_small, [ImpactEvent(0.01, 0.1)]
    )
    p_one_fixed = compile_two_body_impact_plan(
        rub, rub, s_small, s_fixed, [ImpactEvent(0.01, 0.1)]
    )
    assert (
        p_both_free.contacts[0].direct_pa_per_n_s
        < 0.10 * p_one_fixed.contacts[0].direct_pa_per_n_s
    )


def test_hertz_duration_diverges_at_zero_speed():
    assert math.isinf(hertz_duration(0.1, 0.02, 1.0e9, 0.0))
