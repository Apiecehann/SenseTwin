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
    compile_two_body_impact_plan,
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


def test_m3_passivity_under_damping_override_and_seated_bank():
    # Bug #1: Aluminum plate (0.4x0.2x0.002 m, 0.432 kg) striking fixed aluminum sphere at 1 m/s, scale=0.01.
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
    r_eff = 4.0 * math.pi * (bk.gain_rad ** 2) / AIR_IMPEDANCE
    assert float(np.sum(r_eff / damping)) <= 1.0 + 1.0e-12
    # Analytical upper bound on total radiated energy from impulsive kinetic energy:
    e_in = 0.216
    j_max = 2.0 * plan.contacts[0].mass_eff_kg * plan.contacts[0].velocity_m_s
    e_mode_0 = 0.5 * (j_max ** 2) * (bk.per_event_pickup_gains[0] ** 2) / bk.mass_kg
    e_rad_upper = float(np.sum(e_mode_0 * (r_eff / damping)))
    assert e_rad_upper <= e_in * (1.0 + 1.0e-9)

    # Bug #19: Seated striker bank must ALSO receive pair_damping_scale.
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


def test_m3_two_bank_mobility_budget_static_receiver_and_coincident_impulses():
    # Bug #2: Two identical hardwood blocks, one fixed -> combined mobility <= 1/(4*m_red).
    wood = resolve_si_material("hardwood")
    a = BodyGeometrySpec(wood.name, "solid_block", 0.16, (1.0, 0.025, 0.01))
    b = BodyGeometrySpec(wood.name, "solid_block", 0.16, (1.0, 0.025, 0.01), is_static=True)
    plan = compile_two_body_impact_plan(wood, wood, a, b, [ImpactEvent(0.01, 1.0)])
    m_red = plan.contacts[0].mass_eff_kg
    y_a = float(np.sum(plan.body_a.per_event_pickup_gains[0] ** 2 / plan.body_a.mass_kg))
    y_b = float(np.sum(plan.body_b.per_event_pickup_gains[0] ** 2 / plan.body_b.mass_kg))
    assert y_a + y_b <= (1.0 / (4.0 * m_red)) * (1.0 + 1.0e-9)

    # Bug #3: 4 identical simultaneous strikes at the same port coalesce into 1 contact conserving 4*E.
    ev = ImpactEvent(0.02, 0.5, energy_j=0.01)
    plan_coinc = compile_two_body_impact_plan(wood, wood, a, b, [ev, ev, ev, ev])
    assert len(plan_coinc.contacts) == 1
    c0 = plan_coinc.contacts[0]
    assert 0.5 * c0.mass_eff_kg * (c0.velocity_m_s ** 2) == pytest.approx(0.04)


def test_m3_thin_layer_series_compliance_hunt_crossley_and_plastic_radiation():
    # Bug #5: Thin-layer bonded porous_mat converges to relative work residual < 1e-9 even at h=0.1 um.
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

    # Bug #4: Series compliance matches exact turning-point peak force F = k * d^(3/2) at C*k*sqrt(d_H) = 1.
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

    # Bug #6: Exact Hunt-Crossley restitution inversion.
    assert _restitution_from_hc_b(1.5) == pytest.approx(0.487741, rel=1.0e-5)
    for e_tgt in (0.05, 0.25, 0.5, 0.85, 0.99):
        b = _hc_b_from_restitution(e_tgt)
        assert _restitution_from_hc_b(b) == pytest.approx(e_tgt, rel=1.0e-7)


def test_m3_skin_compliance_bounded_and_dipole_cancellation():
    # Bug #8: Skin compliance share strictly in [0, 1] for elastic_rubber on face-indented hardwood.
    rub = resolve_si_material("elastic_rubber")
    wood = resolve_si_material("hardwood")
    sph = BodyGeometrySpec(rub.name, "solid_sphere", 0.08, (0.025, 0.025, 0.025))
    plt = BodyGeometrySpec(wood.name, "flat_plate", 0.5, (0.3, 0.2, 0.018), 0.018, "table_resting", face_indentation=True)
    plan = compile_two_body_impact_plan(rub, wood, sph, plt, [ImpactEvent(0.01, 1.0)], resolved_geometry=True)
    # Skin pressure must be bounded by full-compliance upper limit (compliance_share <= 1.0)
    c0 = plan.contacts[0]
    ind = (1.25 * c0.mass_eff_kg * c0.velocity_m_s**2 / c0.law.k_hertz) ** 0.4
    f_pk = c0.law.k_hertz * (ind ** 1.5)
    r_p = (3.0 * f_pk * 0.025 / (4.0 * c0.law.e_star_pa)) ** (1.0 / 3.0)
    skin_max = RHO_AIR * sph.radius_m * min(sph.radius_m, r_p) / (2.0 * sph.mass_kg)
    assert 0.0 < c0.skin_pa_per_n <= skin_max * (1.0 + 1.0e-9)

    # Bug #9: Two identical nearby free spheres cancel leading dipole in the compact limit (sep << c*tau_c).
    s_small = BodyGeometrySpec(rub.name, "solid_sphere", 0.001, (0.003, 0.003, 0.003))
    s_fixed = BodyGeometrySpec(rub.name, "solid_sphere", 0.001, (0.003, 0.003, 0.003), is_static=True)
    p_both_free = compile_two_body_impact_plan(rub, rub, s_small, s_small, [ImpactEvent(0.01, 0.1)])
    p_one_fixed = compile_two_body_impact_plan(rub, rub, s_small, s_fixed, [ImpactEvent(0.01, 0.1)])
    assert p_both_free.contacts[0].direct_pa_per_n_s < 0.10 * p_one_fixed.contacts[0].direct_pa_per_n_s


def test_m3_clamped_plate_rotation_invariance_box_lid_and_rubber_safety():
    # Bug #10: Clamped plate uses 9M/64 mass for (1,1) and exact 0 displacement at boundary edge.
    steel = resolve_si_material("steel")
    plate = BodyGeometrySpec(steel.name, "flat_plate", 1.0, (0.4, 0.2, 0.002), 0.002, "fixed_static")
    bk_edge = compile_body_resonator(steel, plate, strike_points=[(0.2, 0.0, 0.0)], resolved_contact=True)
    np.testing.assert_allclose(bk_edge.per_event_pickup_gains[0], 0.0, atol=1.0e-12)
    assert bk_edge.mass_kg[0] == pytest.approx(9.0 / 64.0)

    # Bug #11: Swapping (L, W) on isotropic plate produces identical mode frequencies & slide efficiency.
    p_xy = BodyGeometrySpec(steel.name, "flat_plate", 1.0, (0.4, 0.2, 0.002), 0.002, "table_resting")
    p_yx = BodyGeometrySpec(steel.name, "flat_plate", 1.0, (0.2, 0.4, 0.002), 0.002, "table_resting")
    f_xy = sorted(hz for _, _, hz in _table_modes(steel, p_xy))
    f_yx = sorted(hz for _, _, hz in _table_modes(steel, p_yx))
    np.testing.assert_allclose(f_xy, f_yx, rtol=1.0e-12)
    assert _slide_plate_efficiency(steel, p_xy, 3000.0) == pytest.approx(
        _slide_plate_efficiency(steel, p_yx, 3000.0), rel=1.0e-12
    )

    # Bug #13: Steel sealed box labels lid-dominated mode as "plate_11" and radiates both eigenvectors.
    s_box = BodyGeometrySpec(steel.name, "closed_hollow_box", 1.5, (0.12, 0.10, 0.20), 0.004, "edge_clamped")
    ball = BodyGeometrySpec(steel.name, "solid_sphere", 0.05, (0.015, 0.015, 0.015))
    plan_sbox = compile_two_body_impact_plan(steel, steel, ball, s_box, [ImpactEvent(0.01, 0.5)], resolved_geometry=True)
    i_lid = plan_sbox.body_b.labels.index("plate_11")
    i_cav = plan_sbox.body_b.labels.index("cavity")
    assert plan_sbox.body_b.frequency_hz[i_lid] > plan_sbox.body_b.frequency_hz[i_cav]
    rad_hz = {r.frequency_hz for r in plan_sbox.contacts[0].volume_radiators}
    assert plan_sbox.body_b.frequency_hz[i_lid] in rad_hz and plan_sbox.body_b.frequency_hz[i_cav] in rad_hz

    # Bug #14: Supported elastic_rubber closed_hollow_box must NOT crash; rubber sphere must NOT be pad_shear.
    rub = resolve_si_material("elastic_rubber")
    r_box = BodyGeometrySpec(rub.name, "closed_hollow_box", 0.3, (0.15, 0.12, 0.08), 0.004, "table_resting")
    bk_rbox = compile_body_resonator(rub, r_box, contact_load=(ball, steel))
    assert "pad_shear" not in bk_rbox.labels
    r_sph = BodyGeometrySpec(rub.name, "solid_sphere", 0.1, (0.025, 0.025, 0.025), support_boundary="table_resting")
    bk_rsph = compile_body_resonator(rub, r_sph, contact_load=(ball, steel))
    assert "pad_shear" not in bk_rsph.labels


def test_m3_cylinder_area_rocking_floor_order_invariance_and_rail_quadrature():
    # Bug #15: solid_cylinder area_m2 = pi * r^2 independent of height.
    al = resolve_si_material("aluminum")
    c1 = BodyGeometrySpec(al.name, "solid_cylinder", 0.2, (0.025, 0.060, 0.025))
    c2 = BodyGeometrySpec(al.name, "solid_cylinder", 0.4, (0.025, 0.120, 0.025))
    assert c1.area_m2 == pytest.approx(math.pi * 0.025**2)
    assert c1.area_m2 == pytest.approx(c2.area_m2)

    # Bug #16: Signed rocking lever & centered floor strike zero n>=2 shell projection.
    wood = resolve_si_material("hardwood")
    blk = BodyGeometrySpec(wood.name, "solid_block", 0.3, (0.10, 0.08, 0.04), support_boundary="table_resting", face_indentation=True)
    bk_rock = compile_body_resonator(wood, blk, strike_points=[(0.03, 0.0, 0.0), (-0.03, 0.0, 0.0)])
    i_rock = bk_rock.labels.index("support_rock")
    assert bk_rock.per_event_pickup_gains[0, i_rock] == pytest.approx(-bk_rock.per_event_pickup_gains[1, i_rock])

    cup = BodyGeometrySpec.cylinder(al, 0.14, 0.036, 0.155, 0.003, "table_resting")
    bk_cup = compile_body_resonator(al, cup, strike_points=[(0.0, 0.0, 0.0)])
    shell_idx = [i for i, lbl in enumerate(bk_cup.labels) if lbl in ("shell", "axial_shell")]
    np.testing.assert_allclose(bk_cup.per_event_pickup_gains[0, shell_idx], 0.0, atol=1.0e-12)

    # Bug #18: Shared-table bank is invariant to swapping body A and body B.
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

    # Bug #20: Wavelength-adaptive rail quadrature eliminates 95x aliasing blowup at 13,674.51 Hz (19.97 -> 0.210446)!
    slab = BodyGeometrySpec(wood.name, "flat_plate", 13.0, (0.85, 0.48, 0.043), 0.043, "rail_supported", rail_spacing_m=0.66)
    bk_rail = compile_body_resonator(wood, slab, resolved_contact=True)
    idx_13k = int(np.argmin(np.abs(bk_rail.frequency_hz - 13674.51)))
    assert abs(bk_rail.frequency_hz[idx_13k] - 13674.51) < 1.0
    mag_13k = float(math.hypot(bk_rail.gain_rad[idx_13k], bk_rail.quadrature_gain[idx_13k]))
    assert mag_13k == pytest.approx(0.2104461, rel=1.0e-3)


def test_m3_loaded_contact_causality_single_state_and_residual_peak():
    # Bug #21 & #22: Causal per-event footprint & single chronological slab state (later hold damps prior ringing).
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
    # Earlier event footprint & tau_c_s invariant to appending a late hold!
    assert p_single.contacts[0].law.tau_c_s == pytest.approx(p_both.contacts[0].law.tau_c_s, rel=1.0e-12)
    np.testing.assert_allclose(p_single.body_b.per_event_pickup_gains[0], p_both.body_b.per_event_pickup_gains[0], rtol=1.0e-12)

    # Single chronological slab state: adding a zero-impulse 100 N hold at 0.06 s damps prior ringing tail!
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
    # Prefix before t=0.06 s must match to floating-point precision (causality!)
    np.testing.assert_allclose(a_free[:cut], a_held[:cut], atol=1.0e-13, rtol=1.0e-12)
    # Tail after t=0.06 s MUST differ because the 100 N hold damps the existing slab modes!
    assert float(np.max(np.abs(a_held[cut:] - a_free[cut:]))) > 1.0e-4

    # Bug #23: rail_supported solid_block does NOT trigger punch_mass_kg > 0 with quadrature_gain=None.
    blk = BodyGeometrySpec(wood.name, "solid_block", 0.45, (0.24, 0.16, 0.018), support_boundary="rail_supported")
    p_blk = compile_two_body_impact_plan(al, wood, punch, blk, [ev0], pair_contact_radius_m=0.018)
    assert p_blk.punch_mass_kg == 0.0

    # Bug #25: Residual slow push honors both impulse and peak_force_n.
    res = _reconstruct_residual_pulse(0.095, 0.009, 12.0, sr)
    assert float(res.sum() / sr) == pytest.approx(0.095, rel=1.0e-5)
    assert float(np.max(res)) <= 12.05


def test_m3_slide_plan_closure_flat_plate_roll_cantilever_and_validators():
    # Bug #26 & #27: flat_plate normal rolling radiation + sphere bandwidth invariance to contact_radius_m.
    glass = resolve_si_material("glass")
    steel = resolve_si_material("steel")
    s_no_r = BodyGeometrySpec(glass.name, "solid_sphere", 0.08, (0.02, 0.02, 0.02))
    s_eq_r = BodyGeometrySpec(glass.name, "solid_sphere", 0.08, (0.02, 0.02, 0.02), contact_radius_m=0.02)
    plate = BodyGeometrySpec(steel.name, "flat_plate", 5.0, (0.6, 0.4, 0.005), 0.005, "table_resting")
    table = BodyGeometrySpec(steel.name, "flat_table", 5.0, (0.6, 0.4, 0.005), 0.005, "table_resting")
    sp_plate = compile_two_body_slide_plan(glass, steel, s_no_r, plate, 0.2, rolling=True)
    sp_table = compile_two_body_slide_plan(glass, steel, s_no_r, table, 0.2, rolling=True)
    sp_rep = compile_two_body_slide_plan(glass, steel, s_eq_r, table, 0.2, rolling=True)
    assert sp_plate.structural_share > 0.5 and sp_plate.normal_pressure_per_sqrt_w > 0.1
    assert sp_plate.normal_pressure_per_sqrt_w == pytest.approx(sp_table.normal_pressure_per_sqrt_w, rel=1.0e-12)
    assert sp_table.cutoff_hz == pytest.approx(sp_rep.cutoff_hz, rel=1.0e-12)

    # Closed SlidePlan with contact_kd & smooth_patch keeps pressure_corner_hz < cutoff_hz and consistent loss_eta!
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

    # Bug #29 & #30: Cantilever tip-normalized pickup = 1.0, rejects negative dashpot; hertz_duration(0) = inf; ModalBank validates.
    cb = cantilever_bank(steel, (0.2, 0.02, 0.002), 0.2, 0.06, 0.0)
    np.testing.assert_allclose(cb.per_event_pickup_gains[0], 1.0)
    with pytest.raises(ValueError):
        cantilever_bank(steel, (0.2, 0.02, 0.002), 0.2, 0.06, -10.0)
    assert math.isinf(hertz_duration(0.1, 0.02, 1.0e9, 0.0))
    with pytest.raises(ValueError):
        ModalBank(np.array([100.0]), np.array([np.nan]), np.array([1.0]), np.array([1.0]), np.ones((1, 1)), ("m",), np.array([0.01]))
