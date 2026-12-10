"""Physics laws: passivity, mode composition, compliance and loaded contact."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    _dipole_cross_integral,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact.stages import (
    _carries_shared_table,
    _fold_shared_table,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact.volume import (
    _box_pressure_scale,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_f,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.contact import (
    _hc_b_from_restitution,
    _restitution_from_hc_b,
    compute_two_body_contact_law,
    hertz_duration,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    _slide_plate_efficiency,
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _table_modes,
    cantilever_bank,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.loaded_contact import held_receiver, _reconstruct_residual_pulse
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material


def test_damped_impact_plan_stays_passive():
    # Aluminum plate (0.4x0.2x0.002 m, 0.432 kg) at 1 m/s, scale=0.01.
    al = resolve_si_material("aluminum")
    plate = BodyGeometrySpec(al.name, "flat_plate", 0.432, (0.4, 0.2, 0.002), 0.002, "free")
    sphere = BodyGeometrySpec(al.name, "solid_sphere", 0.1, (0.02, 0.02, 0.02), is_static=True)
    plan = compile_two_body_impact_plan(
        al, al, plate, sphere, [ImpactEvent(0.01, 1.0, energy_j=0.216)], pair_damping_scale=0.01
    )
    bk = plan.body_a
    # Every mode's 4*pi spherical radiated energy ratio R_rad / (2*M*gamma) must be <= 1.0!
    gamma = np.log(1000.0) / bk.rt60_s
    damping = 2.0 * bk.mass_kg * gamma
    r_eff = 4.0 * math.pi * (bk.radiation_magnitude ** 2) / AIR_IMPEDANCE
    assert np.all(r_eff <= damping * (1.0 + 1.0e-12))
    # Analytical upper bound on total radiated energy from impulsive kinetic energy:
    e_in = 0.216
    j_max = 2.0 * plan.contacts[0].mass_eff_kg * plan.contacts[0].velocity_m_s
    e_mode_0 = 0.5 * (j_max ** 2) * (bk.per_event_pickup_gains[0] ** 2) / bk.mass_kg
    e_rad_upper = float(np.sum(e_mode_0 * (r_eff / damping)))
    assert e_rad_upper <= e_in * (1.0 + 1.0e-9)


def test_pair_damping_scale_reaches_seated_bank():
    wood = resolve_si_material("hardwood")
    blk_a = BodyGeometrySpec(wood.name, "solid_block", 0.2, (0.08, 0.06, 0.04), support_boundary="free")
    blk_b = BodyGeometrySpec(wood.name, "solid_block", 0.2, (0.08, 0.06, 0.04), support_boundary="table_resting")
    table = BodyGeometrySpec(wood.name, "flat_table", 20.0, (1.0, 0.6, 0.04))
    p1 = compile_two_body_impact_plan(
        wood, wood, blk_a, blk_b, [ImpactEvent(0.01, 0.5, a_on_support=True)], table, pair_damping_scale=1.0
    )
    p2 = compile_two_body_impact_plan(
        wood, wood, blk_a, blk_b, [ImpactEvent(0.01, 0.5, a_on_support=True)], table, pair_damping_scale=2.0
    )
    non_tbl = np.array(p1.body_a.labels) != "table"
    assert float(np.mean(p2.body_a.rt60_s[non_tbl])) < 0.7 * float(np.mean(p1.body_a.rt60_s[non_tbl]))


def test_two_bank_mobility_meets_reduced_mass_bound():
    # Two identical hardwood blocks, one fixed: combined mobility <= 1/(4*m_red).
    wood = resolve_si_material("hardwood")
    a = BodyGeometrySpec(wood.name, "solid_block", 0.16, (1.0, 0.025, 0.01))
    b = BodyGeometrySpec(wood.name, "solid_block", 0.16, (1.0, 0.025, 0.01), is_static=True)
    plan = compile_two_body_impact_plan(wood, wood, a, b, [ImpactEvent(0.01, 1.0)])
    m_red = plan.contacts[0].mass_eff_kg
    y_a = float(np.sum(plan.body_a.per_event_pickup_gains[0] ** 2 / plan.body_a.mass_kg))
    y_b = float(np.sum(plan.body_b.per_event_pickup_gains[0] ** 2 / plan.body_b.mass_kg))
    assert y_a + y_b <= (1.0 / (4.0 * m_red)) * (1.0 + 1.0e-9)


def test_coincident_strikes_coalesce_into_one_contact():
    wood = resolve_si_material("hardwood")
    a = BodyGeometrySpec(wood.name, "solid_block", 0.16, (1.0, 0.025, 0.01))
    b = BodyGeometrySpec(wood.name, "solid_block", 0.16, (1.0, 0.025, 0.01), is_static=True)
    ev = ImpactEvent(0.02, 0.5, energy_j=0.01)
    plan_coinc = compile_two_body_impact_plan(wood, wood, a, b, [ev, ev, ev, ev])
    assert len(plan_coinc.contacts) == 1
    c0 = plan_coinc.contacts[0]
    assert 0.5 * c0.mass_eff_kg * (c0.velocity_m_s ** 2) == pytest.approx(0.04)


def test_bonded_compliance_balances_impact_work():
    # Thin-layer bonded porous_mat converges to relative work residual < 1e-9 even at h=0.1 um.
    steel = resolve_si_material("steel")
    mat = resolve_si_material("woven_textile_mat")
    ball = BodyGeometrySpec(steel.name, "solid_sphere", 0.1, (0.02, 0.02, 0.02))
    for h in (1.0e-6, 1.0e-7):
        pad = BodyGeometrySpec(mat.name, "porous_mat", 0.05, (0.2, 0.2, h), h, "table_resting", is_static=True)
        law = compute_two_body_contact_law(steel, mat, ball, pad, 1.0, 0.1)
        work = 0.5 * 0.1 * 1.0**2
        delta = (1.25 * 0.1 * 1.0**2 / law.k_hertz) ** 0.4
        k_bare = 4.0 / 3.0 * law.e_star_pa * math.sqrt(0.02)
        mod = mat.contact_modulus_pa * (1 - mat.poisson) / ((1 + mat.poisson) * (1 - 2 * mat.poisson))
        base = math.pi * mod * 0.02 / h
        w_check = 0.4 * k_bare * (delta ** 2.5) + base * (delta ** 3) / 3.0
        assert abs(w_check - work) / work < 1.0e-9


def test_series_compliance_matches_turning_force():
    steel = resolve_si_material("steel")
    ball = BodyGeometrySpec(steel.name, "solid_sphere", 0.1, (0.02, 0.02, 0.02))
    bare = compute_two_body_contact_law(steel, steel, ball, ball, 1.0, 0.05)
    d_h = (1.25 * 0.05 * 1.0**2 / bare.k_hertz) ** 0.4
    c_ser = 1.0 / (bare.k_hertz * math.sqrt(d_h))
    ser = compute_two_body_contact_law(steel, steel, ball, ball, 1.0, 0.05, local_flex_compliance_m_n=c_ser)
    # Exact u from u^2.5 + 1.25*u^3 = 1 is u = 0.7461024...
    u_exact = 0.74610243
    f_exact = bare.k_hertz * ((u_exact * d_h) ** 1.5)
    d_ser = (1.25 * 0.05 * 1.0**2 / ser.k_hertz) ** 0.4
    f_ser = ser.k_hertz * (d_ser ** 1.5)
    assert f_ser == pytest.approx(f_exact, rel=1.0e-6)


def test_hunt_crossley_inversion_is_exact():
    assert _restitution_from_hc_b(1.5) == pytest.approx(0.487741, rel=1.0e-5)
    for e_tgt in (0.05, 0.25, 0.5, 0.85, 0.99):
        b = _hc_b_from_restitution(e_tgt)
        assert _restitution_from_hc_b(b) == pytest.approx(e_tgt, rel=1.0e-7)


def test_skin_pressure_stays_under_compliance_bound():
    # Skin pressure must be bounded by full-compliance upper limit (compliance_share <= 1.0)
    rub = resolve_si_material("elastic_rubber")
    wood = resolve_si_material("hardwood")
    sph = BodyGeometrySpec(rub.name, "solid_sphere", 0.08, (0.025, 0.025, 0.025))
    plt = BodyGeometrySpec(wood.name, "flat_plate", 0.5, (0.3, 0.2, 0.018), 0.018, "table_resting", face_indentation=True)
    plan = compile_two_body_impact_plan(rub, wood, sph, plt, [ImpactEvent(0.01, 1.0)], resolved_geometry=True)
    c0 = plan.contacts[0]
    ind = (1.25 * c0.mass_eff_kg * c0.velocity_m_s**2 / c0.law.k_hertz) ** 0.4
    f_pk = c0.law.k_hertz * (ind ** 1.5)
    r_p = (3.0 * f_pk * 0.025 / (4.0 * c0.law.e_star_pa)) ** (1.0 / 3.0)
    skin_max = RHO_AIR * sph.radius_m * min(sph.radius_m, r_p) / (2.0 * sph.mass_kg)
    assert 0.0 < c0.skin_pa_per_n <= skin_max * (1.0 + 1.0e-9)


def test_free_spheres_cancel_the_leading_dipole():
    rub = resolve_si_material("elastic_rubber")
    s_small = BodyGeometrySpec(rub.name, "solid_sphere", 0.001, (0.003, 0.003, 0.003))
    s_fixed = BodyGeometrySpec(rub.name, "solid_sphere", 0.001, (0.003, 0.003, 0.003), is_static=True)
    p_both_free = compile_two_body_impact_plan(rub, rub, s_small, s_small, [ImpactEvent(0.01, 0.1)])
    p_one_fixed = compile_two_body_impact_plan(rub, rub, s_small, s_fixed, [ImpactEvent(0.01, 0.1)])
    assert p_both_free.contacts[0].direct_pa_per_n_s < 0.10 * p_one_fixed.contacts[0].direct_pa_per_n_s


def test_clamped_plate_uses_a_clamped_mode_shape():
    steel = resolve_si_material("steel")
    plate = BodyGeometrySpec(steel.name, "flat_plate", 1.0, (0.4, 0.2, 0.002), 0.002, "fixed_static")
    bk_edge = compile_body_resonator(steel, plate, strike_points=[(0.2, 0.0, 0.0)], resolved_contact=True)
    np.testing.assert_allclose(bk_edge.per_event_pickup_gains[0], 0.0, atol=1.0e-12)
    assert bk_edge.mass_kg[0] == pytest.approx(9.0 / 64.0)


def test_isotropic_plate_ignores_dimension_swap():
    steel = resolve_si_material("steel")
    p_xy = BodyGeometrySpec(steel.name, "flat_plate", 1.0, (0.4, 0.2, 0.002), 0.002, "table_resting")
    p_yx = BodyGeometrySpec(steel.name, "flat_plate", 1.0, (0.2, 0.4, 0.002), 0.002, "table_resting")
    f_xy = sorted(hz for _, _, hz in _table_modes(steel, p_xy))
    f_yx = sorted(hz for _, _, hz in _table_modes(steel, p_yx))
    np.testing.assert_allclose(f_xy, f_yx, rtol=1.0e-12)
    assert _slide_plate_efficiency(steel, p_xy, 3000.0) == pytest.approx(
        _slide_plate_efficiency(steel, p_yx, 3000.0), rel=1.0e-12
    )


def test_sealed_box_radiates_its_panel_modes():
    """A sealed box radiates the panels its cavity loads.

    The box has no separate air row any more: the cavity is the panels'
    stiffness, so the lowest modes of the bank are the panels' own and they
    are the ones the enclosure's volume radiators carry.
    """
    steel = resolve_si_material("steel")
    s_box = BodyGeometrySpec(steel.name, "closed_hollow_box", 1.5,
                             (0.12, 0.10, 0.20), 0.004, "edge_clamped")
    ball = BodyGeometrySpec(steel.name, "solid_sphere", 0.05,
                            (0.015, 0.015, 0.015))
    plan_sbox = compile_two_body_impact_plan(
        steel, steel, ball, s_box, [ImpactEvent(0.01, 0.5)],
        resolved_geometry=True)
    bank = plan_sbox.body_b
    assert len(bank.labels) >= 24
    assert set(bank.labels) <= {"plate_11", "plate_12", "plate_13",
                                "plate_14", "plate_21", "plate_22",
                                "plate_23", "plate_31"}
    rad_hz = {r.frequency_hz for r in plan_sbox.contacts[0].volume_radiators}
    assert rad_hz
    assert min(rad_hz) == pytest.approx(bank.frequency_hz[0], rel=1.0e-12)


def _rubber_hollow_box():
    rub = resolve_si_material("elastic_rubber")
    return BodyGeometrySpec(
        rub.name, "closed_hollow_box", 0.3, (0.15, 0.12, 0.08), 0.004, "table_resting"
    )


def _rubber_sphere():
    rub = resolve_si_material("elastic_rubber")
    return BodyGeometrySpec(
        rub.name, "solid_sphere", 0.1, (0.025, 0.025, 0.025), support_boundary="table_resting"
    )


@pytest.mark.parametrize(
    "rubber_body",
    [_rubber_hollow_box, _rubber_sphere],
    ids=["hollow-box", "sphere"],
)
def test_rubber_body_has_no_pad_shear_mode(rubber_body):
    steel = resolve_si_material("steel")
    ball = BodyGeometrySpec(steel.name, "solid_sphere", 0.05, (0.015, 0.015, 0.015))
    rub = resolve_si_material("elastic_rubber")
    bank = compile_body_resonator(rub, rubber_body(), contact_load=(ball, steel))
    assert "pad_shear" not in bank.labels


def test_solid_cylinder_area_ignores_height():
    al = resolve_si_material("aluminum")
    c1 = BodyGeometrySpec(al.name, "solid_cylinder", 0.2, (0.025, 0.060, 0.025))
    c2 = BodyGeometrySpec(al.name, "solid_cylinder", 0.4, (0.025, 0.120, 0.025))
    assert c1.area_m2 == pytest.approx(math.pi * 0.025**2)
    assert c1.area_m2 == pytest.approx(c2.area_m2)


def _rocking_block():
    wood = resolve_si_material("hardwood")
    return wood, BodyGeometrySpec(
        wood.name, "solid_block", 0.3, (0.10, 0.08, 0.04),
        support_boundary="table_resting", face_indentation=True)


def test_the_block_has_no_support_rows_yet():
    """Stage 1 drops the block's support heave and rock rows."""
    wood, blk = _rocking_block()
    bank = compile_body_resonator(wood, blk)
    assert not {"support_heave", "support_rock"} & set(bank.labels)


@pytest.mark.xfail(strict=True, reason=(
    "a block rocking on its support is a contact group: stage 1 drops the "
    "support heave and rock rows and stage 2 rebuilds them from the contact "
    "geometry, which is also what makes an antisymmetric strike pair flip "
    "the rocking gain"))
def test_antisymmetric_strikes_flip_rocking_gain():
    wood, blk = _rocking_block()
    bk_rock = compile_body_resonator(
        wood, blk, strike_points=[(0.03, 0.0, 0.0), (-0.03, 0.0, 0.0)])
    i_rock = bk_rock.labels.index("support_rock")
    assert bk_rock.per_event_pickup_gains[0, i_rock] == pytest.approx(-bk_rock.per_event_pickup_gains[1, i_rock])


def test_centered_floor_strike_has_no_shell_gain():
    al = resolve_si_material("aluminum")
    cup = BodyGeometrySpec.cylinder(al, 0.14, 0.036, 0.155, 0.003, "table_resting")
    bk_cup = compile_body_resonator(al, cup, strike_points=[(0.0, 0.0, 0.0)])
    shell_idx = [i for i, lbl in enumerate(bk_cup.labels) if lbl in ("shell", "axial_shell")]
    np.testing.assert_allclose(bk_cup.per_event_pickup_gains[0, shell_idx], 0.0, atol=1.0e-12)


def test_shared_table_bank_is_swap_invariant():
    wood = resolve_si_material("hardwood")
    steel = resolve_si_material("steel")
    table = BodyGeometrySpec(wood.name, "flat_table", 25.0, (1.2, 0.8, 0.05))
    bw = BodyGeometrySpec(wood.name, "solid_block", 0.2, (0.08, 0.06, 0.04), support_boundary="table_resting")
    bs = BodyGeometrySpec(steel.name, "solid_block", 0.2, (0.04, 0.04, 0.04), support_boundary="table_resting")
    p_ws = compile_two_body_impact_plan(wood, steel, bw, bs, [ImpactEvent(0.01, 0.5)], table)
    p_sw = compile_two_body_impact_plan(steel, wood, bs, bw, [ImpactEvent(0.01, 0.5)], table)
    tw1 = np.array(p_ws.body_a.labels) == "table"
    tw2 = np.array(p_sw.body_a.labels) == "table"
    np.testing.assert_allclose(p_ws.body_a.frequency_hz[tw1], p_sw.body_a.frequency_hz[tw2], rtol=1.0e-12)
    np.testing.assert_allclose(p_ws.body_a.rt60_s[tw1], p_sw.body_a.rt60_s[tw2], rtol=1.0e-12)
    np.testing.assert_allclose(p_ws.body_a.gain_rad[tw1], p_sw.body_a.gain_rad[tw2], rtol=1.0e-12)


def _table_pressure(bank, event_index):
    """One-metre pressure one bank's bench modes deliver for one event."""
    table = np.asarray(bank.labels) == "table"
    return (bank.per_event_pickup_gains[event_index, table]
            * bank.radiation_gain[table] / bank.mass_kg[table])


def _bench_bank(pickups, gains, masses):
    """A bank whose only modes are the shared bench."""
    count = len(gains)
    return ModalBank(
        np.arange(1, count + 1) * 200.0,
        np.full(count, 0.08),
        np.asarray(masses, dtype=float),
        np.asarray(gains, dtype=complex),
        np.asarray(pickups, dtype=float)[None, :],
        ("table",) * count,
        np.full(count, 0.01),
    )


def test_shared_table_folds_two_drives_into_one_phasor():
    # Both banks hold the same bench, so its two drives are coherent: the
    # carried pressure must be their phasor sum, not a power split.
    gains = np.array([40.0, 20.0])
    bank_a = _bench_bank([0.10, 0.05], gains, [4.0, 4.0])
    bank_b = _bench_bank([0.08, 0.04], gains, [4.0, 4.0])
    a_table = np.asarray(bank_a.labels) == "table"
    b_table = np.asarray(bank_b.labels) == "table"
    folded_a, folded_b = _fold_shared_table(bank_a, bank_b, a_table, b_table)
    expected = _table_pressure(bank_a, 0) + _table_pressure(bank_b, 0)
    carried = _table_pressure(folded_a, 0)
    np.testing.assert_allclose(carried, expected, rtol=1.0e-12)
    # A power sum would have carried the hypotenuse of the two drives instead.
    drive_a = np.abs(_table_pressure(bank_a, 0))
    drive_b = np.abs(_table_pressure(bank_b, 0))
    incoherent = np.sqrt(drive_a ** 2 + drive_b ** 2)
    assert np.all(np.abs(carried) > incoherent + 0.1)
    assert not np.any(folded_b.per_event_pickup_gains[:, b_table])


def test_shared_table_fold_needs_both_banks():
    bank_a = _bench_bank([0.10], [40.0], [4.0])
    plain = ModalBank(np.array([900.0]), np.array([0.05]), np.array([0.3]),
                      np.array([2.0 + 0j]), np.ones((1, 1)), ("plate",),
                      np.array([0.01]))
    _, _, shared = _carries_shared_table(bank_a, plain)
    assert not shared


def test_dipole_cross_term_is_the_coherent_interference():
    # Zero centre separation: two opposite displaced volumes cancel to
    # (u_a - u_b)^2/3, so the cross term carries the coherence, not a phase.
    assert _dipole_cross_integral(0.0) == pytest.approx(1.0 / 3.0)
    # Far apart: no interference is left at any pulse frequency.
    assert _dipole_cross_integral(4.0) < 1.0e-2
    assert _dipole_cross_integral(1.0) < _dipole_cross_integral(0.1)


def _box_bank(rt60):
    return ModalBank(
        np.array([500.0]), np.array([rt60]), np.array([0.01]),
        np.array([1.0 + 0j]), np.ones((1, 1)), ("plate_11",),
        np.array([0.01]),
    )


def test_box_pressure_scale_is_a_passivity_bound():
    # The coherent lid sum is bounded by the modes' dissipated power, which
    # is a Cauchy-Schwarz factor and needs no phase.
    ports = [(0, 0.3 * 0.2, 0.3)]
    resonant = _box_pressure_scale(_box_bank(10.0), ports)
    damped = _box_pressure_scale(_box_bank(1.0e-4), ports)
    assert damped == pytest.approx(1.0)
    # A lightly damped lid would over-radiate without the bound.
    assert 0.0 < resonant < damped


def test_shared_table_pressure_is_carried_once():
    wood = resolve_si_material("hardwood")
    steel = resolve_si_material("steel")
    table = BodyGeometrySpec(wood.name, "flat_table", 25.0, (1.2, 0.8, 0.05))
    block_w = BodyGeometrySpec(wood.name, "solid_block", 0.2,
                               (0.08, 0.06, 0.04),
                               support_boundary="table_resting")
    block_s = BodyGeometrySpec(steel.name, "solid_block", 0.2,
                               (0.04, 0.04, 0.04),
                               support_boundary="table_resting")
    plan = compile_two_body_impact_plan(
        wood, steel, block_w, block_s, [ImpactEvent(0.01, 0.5)], table)
    table_a = np.asarray(plan.body_a.labels) == "table"
    table_b = np.asarray(plan.body_b.labels) == "table"
    np.testing.assert_allclose(plan.body_a.frequency_hz[table_a],
                               plan.body_b.frequency_hz[table_b], rtol=1.0e-12)
    folded = plan.body_b.per_event_pickup_gains[0, table_b]
    np.testing.assert_allclose(folded, 0.0)
    assert np.any(np.abs(_table_pressure(plan.body_a, 0)) > 0.0)


def test_rail_quadrature_suppresses_aliasing():
    wood = resolve_si_material("hardwood")
    slab = BodyGeometrySpec(wood.name, "flat_plate", 13.0, (0.85, 0.48, 0.043), 0.043, "rail_supported", rail_spacing_m=0.66)
    bk_rail = compile_body_resonator(wood, slab, resolved_contact=True)
    idx_13k = int(np.argmin(np.abs(bk_rail.frequency_hz - 13674.51)))
    assert abs(bk_rail.frequency_hz[idx_13k] - 13674.51) < 1.0
    mag_13k = float(math.hypot(bk_rail.gain_rad[idx_13k], bk_rail.quadrature_gain[idx_13k]))
    assert mag_13k == pytest.approx(0.2104461, rel=1.0e-3)


def _held_strike_pair():
    """A punch strike and the same strike followed by a 100 N hold."""
    wood = resolve_si_material("hardwood")
    al = resolve_si_material("aluminum")
    punch = BodyGeometrySpec(al.name, "solid_cylinder", 0.318, (0.025, 0.06, 0.025))
    board = BodyGeometrySpec(
        wood.name, "flat_plate", 0.45, (0.24, 0.16, 0.018), 0.018, "rail_supported",
        rail_spacing_m=0.17, flexural_modulus_pa=1.2e9
    )
    ev0 = ImpactEvent(0.01, 0.4, energy_j=0.003)
    ev1_hold = ImpactEvent(0.06, 0.05, energy_j=1.0e-6, load_intervals=((0.0, 0.02, 100.0, 2.0e-6),))
    p_single = compile_two_body_impact_plan(al, wood, punch, board, [ev0], pair_contact_radius_m=0.018)
    p_both = compile_two_body_impact_plan(al, wood, punch, board, [ev0, ev1_hold], pair_contact_radius_m=0.018)
    return p_single, p_both


def test_late_hold_keeps_the_earlier_footprint():
    p_single, p_both = _held_strike_pair()
    assert p_single.contacts[0].law.tau_c_s == pytest.approx(p_both.contacts[0].law.tau_c_s, rel=1.0e-12)
    np.testing.assert_allclose(p_single.body_b.per_event_pickup_gains[0], p_both.body_b.per_event_pickup_gains[0], rtol=1.0e-12)


def test_held_contact_acts_after_onset():
    p_single, p_both = _held_strike_pair()
    sr = 48000
    n = int(0.12 * sr)
    pulse0 = np.zeros(120)
    pulse0[48:68] = 50.0 * np.sin(np.linspace(0, math.pi, 20))
    pulse1_zero = np.zeros(20)
    a_free = np.zeros(n)
    a_held = np.zeros(n)
    held_receiver(a_free, p_single, [pulse0], sr)
    held_receiver(a_held, p_both, [pulse0, pulse1_zero], sr)
    cut = int(0.06 * sr)
    # Prefix before t=0.06 s must match to floating-point precision.
    np.testing.assert_allclose(a_free[:cut], a_held[:cut], atol=1.0e-13, rtol=1.0e-12)
    # Tail after t=0.06 s must differ because the 100 N hold damps the existing slab modes.
    assert float(np.max(np.abs(a_held[cut:] - a_free[cut:]))) > 1.0e-4


def test_rail_supported_plan_has_zero_punch_mass():
    wood = resolve_si_material("hardwood")
    al = resolve_si_material("aluminum")
    punch = BodyGeometrySpec(al.name, "solid_cylinder", 0.318, (0.025, 0.06, 0.025))
    ev0 = ImpactEvent(0.01, 0.4, energy_j=0.003)
    blk = BodyGeometrySpec(wood.name, "solid_block", 0.45, (0.24, 0.16, 0.018), support_boundary="rail_supported")
    p_blk = compile_two_body_impact_plan(al, wood, punch, blk, [ev0], pair_contact_radius_m=0.018)
    assert p_blk.punch_mass_kg == 0.0


def test_residual_pulse_honors_impulse_and_peak():
    sr = 48000
    res = _reconstruct_residual_pulse(0.095, 0.009, 12.0, sr)
    assert float(res.sum() / sr) == pytest.approx(0.095, rel=1.0e-5)
    assert float(np.max(res)) <= 12.05


def test_rolling_slide_plan_radiates_normal_pressure():
    glass = resolve_si_material("glass")
    steel = resolve_si_material("steel")
    s_no_r = BodyGeometrySpec(glass.name, "solid_sphere", 0.08, (0.02, 0.02, 0.02))
    plate = BodyGeometrySpec(steel.name, "flat_plate", 5.0, (0.6, 0.4, 0.005), 0.005, "table_resting")
    table = BodyGeometrySpec(steel.name, "flat_table", 5.0, (0.6, 0.4, 0.005), 0.005, "table_resting")
    sp_plate = compile_two_body_slide_plan(glass, steel, s_no_r, plate, 0.2, rolling=True)
    sp_table = compile_two_body_slide_plan(glass, steel, s_no_r, table, 0.2, rolling=True)
    assert sp_plate.structural_share > 0.5 and sp_plate.normal_pressure_per_sqrt_w > 0.1
    assert sp_plate.normal_pressure_per_sqrt_w == pytest.approx(sp_table.normal_pressure_per_sqrt_w, rel=1.0e-12)


def test_slide_cutoff_ignores_sphere_contact_radius():
    glass = resolve_si_material("glass")
    steel = resolve_si_material("steel")
    s_no_r = BodyGeometrySpec(glass.name, "solid_sphere", 0.08, (0.02, 0.02, 0.02))
    s_eq_r = BodyGeometrySpec(glass.name, "solid_sphere", 0.08, (0.02, 0.02, 0.02), contact_radius_m=0.02)
    table = BodyGeometrySpec(steel.name, "flat_table", 5.0, (0.6, 0.4, 0.005), 0.005, "table_resting")
    sp_table = compile_two_body_slide_plan(glass, steel, s_no_r, table, 0.2, rolling=True)
    sp_rep = compile_two_body_slide_plan(glass, steel, s_eq_r, table, 0.2, rolling=True)
    assert sp_table.cutoff_hz == pytest.approx(sp_rep.cutoff_hz, rel=1.0e-12)


def test_contact_stiffness_closes_the_slide_plan():
    glass = resolve_si_material("glass")
    steel = resolve_si_material("steel")
    s_no_r = BodyGeometrySpec(glass.name, "solid_sphere", 0.08, (0.02, 0.02, 0.02))
    plate = BodyGeometrySpec(steel.name, "flat_plate", 5.0, (0.6, 0.4, 0.005), 0.005, "table_resting")
    sp_guided_0 = compile_two_body_slide_plan(
        glass, steel, s_no_r, plate, 0.2, guided=True, contact_kd=None, smooth_patch=True
    )
    sp_kd = compile_two_body_slide_plan(
        glass, steel, s_no_r, plate, 0.2, guided=True, contact_kd=500.0, smooth_patch=True
    )
    assert sp_kd.cutoff_hz < sp_guided_0.cutoff_hz
    assert sp_kd.pressure_corner_hz < sp_kd.cutoff_hz
    assert 0.0 < sp_kd.plate_work_share < 1.0
    np.testing.assert_allclose(
        sp_kd.receiver.rt60_s * math.pi * sp_kd.receiver.frequency_hz * sp_kd.receiver.loss_eta,
        math.log(1000.0),
        rtol=1.0e-12,
    )


def test_cantilever_tip_pickup_is_unity():
    steel = resolve_si_material("steel")
    cb = cantilever_bank(steel, (0.2, 0.02, 0.002), 0.2, 0.06, 0.0)
    np.testing.assert_allclose(cb.per_event_pickup_gains[0], 1.0)


def test_cantilever_bank_rejects_negative_dashpot():
    steel = resolve_si_material("steel")
    with pytest.raises(ValueError):
        cantilever_bank(steel, (0.2, 0.02, 0.002), 0.2, 0.06, -10.0)


def test_hertz_duration_diverges_at_zero_speed():
    assert math.isinf(hertz_duration(0.1, 0.02, 1.0e9, 0.0))


def test_modal_bank_rejects_non_finite_frequencies():
    with pytest.raises(ValueError):
        ModalBank(np.array([100.0]), np.array([np.nan]), np.array([1.0]), np.array([1.0]), np.ones((1, 1)), ("m",), np.array([0.01]))
