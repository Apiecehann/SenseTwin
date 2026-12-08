"""Confirmed findings from the adversarial diff review."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[3]
ENGINE_DIR = ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from sensetwin.sensors.audio.pbr_engine import release_materials
from scripts import render_sonic_bench_pbr as batch
from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine import evidence_geometry as eg
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    CompiledContact,
    CompiledImpactPlan,
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.contact import ContactLaw
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
    panel_radiation,
)
from reference_kernel import _modal_reference
from sensetwin.sensors.audio.pbr_engine import loaded_contact as lc
from sensetwin.sensors.audio.pbr_engine import usd_geometry as ug
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.supplement import (
    WorldSonusFluidSupplement,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from test_physical_plan_gates import observation, renderer


def test_codex_a_hc_stride_unequal_passivity_shared_table_and_sample_coalesce(renderer):
    # Pass A #1: Heavily damped Hunt-Crossley bounce (kd=600) must NOT overflow native force stride!
    rub = resolve_si_material("elastic_rubber")
    mat = resolve_si_material("woven_textile_mat")
    ball = BodyGeometrySpec(rub.name, "solid_sphere", 0.14, (0.032, 0.032, 0.032))
    pad = BodyGeometrySpec(mat.name, "porous_mat", 0.5, (0.4, 0.4, 0.0125), is_static=True, support_boundary="fixed_static")
    plan_b = compile_two_body_impact_plan(rub, mat, ball, pad, [ImpactEvent(0.01, 1.0, (0.0, 0.0, 0.0), 0.07)], contact_kd=600.0)
    assert plan_b.contacts[0].law.diss_hc > 50.0
    # Verify real native DLL (if present) or reference backend succeeds without returning -3!
    audio, _, _, _, _ = renderer._principled_native(plan_b, SR // 2, np.ones(SR // 2))
    assert np.all(np.isfinite(audio)) and float(np.max(np.abs(audio))) > 0.0
    for cand in (ROOT / "build" / "libsdt_pbr_fluid.so", ROOT / ".pytest_cache" / "native66" / "pbr.dll"):
        if cand.exists():
            real_r = PBRPhysicalRenderer(renderer.lib, cand)
            a_real, _, _, _, _ = real_r._principled_native(plan_b, SR // 2, np.ones(SR // 2))
            assert np.all(np.isfinite(a_real)) and float(np.max(np.abs(a_real))) > 0.0
            break

    # Pass A #2: Unequal simultaneous strikes (8 x 1 m/s center + 8 x 0.001 m/s edge) stay strictly passive!
    al = resolve_si_material("aluminum")
    plate = BodyGeometrySpec(al.name, "flat_plate", 0.432, (0.4, 0.4, 0.001), 0.001, "edge_clamped")
    striker = BodyGeometrySpec(al.name, "solid_sphere", 0.432, (0.03, 0.03, 0.03))
    evs = (
        [ImpactEvent(0.01, 1.0, (0.001 * i, 0.0, 0.0)) for i in range(8)]
        + [ImpactEvent(0.01, 0.001, (0.18 - 0.001 * i, 0.18, 0.0)) for i in range(8)]
    )
    p_un = compile_two_body_impact_plan(al, al, striker, plate, evs)
    e_in_tot = sum(0.5 * c.mass_eff_kg * c.velocity_m_s ** 2 for c in p_un.contacts)
    imps = np.array([c.mass_eff_kg * c.velocity_m_s for c in p_un.contacts])
    # Worst-case elastic rebound (2*I): total modal kinetic energy across both banks <= E_in_tot!
    e_mod_max = 0.0
    for bk in (p_un.body_a, p_un.body_b):
        if len(bk.mass_kg):
            g_w = (imps[:, None] * bk.per_event_pickup_gains).sum(axis=0)
            e_mod_max += 2.0 * float(np.sum(g_w ** 2 / bk.mass_kg))
    assert e_mod_max <= e_in_tot * 1.01

    # Pass A #7: Shared-table output is invariant to swapping (A, B) AND invariant to later seated strikes!
    wd = resolve_si_material("hardwood")
    gl = resolve_si_material("glass")
    tab = BodyGeometrySpec(wd.name, "flat_table", wd.density_kg_m3 * 1.0 * 0.6 * 0.04, (1.0, 0.6, 0.04))
    ba = BodyGeometrySpec(al.name, "solid_block", 0.2, (0.05, 0.05, 0.03), support_boundary="table_resting")
    bb = BodyGeometrySpec(wd.name, "solid_block", 0.2, (0.08, 0.08, 0.04), support_boundary="table_resting")
    p_ab = compile_two_body_impact_plan(al, wd, ba, bb, [ImpactEvent(0.01, 0.5, (0.0, 0.0, 0.0), 0.01)], tab)
    p_ba = compile_two_body_impact_plan(wd, al, bb, ba, [ImpactEvent(0.01, 0.5, (0.0, 0.0, 0.0), 0.01)], tab)
    def _table_amp(plan, ev_i):
        tot = 0.0
        for bk in (plan.body_a, plan.body_b):
            mask = np.asarray(bk.labels) == "table"
            if mask.any():
                tot = tot + bk.per_event_pickup_gains[ev_i, mask] * bk.gain_rad[mask] / bk.mass_kg[mask]
        return tot
    np.testing.assert_allclose(_table_amp(p_ab, 0), _table_amp(p_ba, 0), rtol=1.0e-12)

    ba_free = BodyGeometrySpec(al.name, "solid_block", 0.2, (0.05, 0.05, 0.03), support_boundary="free")
    bg_rest = BodyGeometrySpec(gl.name, "solid_block", 0.2, (0.06, 0.06, 0.025), support_boundary="table_resting")
    e0_f = ImpactEvent(0.01, 0.5, (0.0, 0.0, 0.0), 0.01, a_on_support=False)
    e1_s = ImpactEvent(0.10, 0.5, (0.0, 0.0, 0.0), 0.01, a_on_support=True)
    p_one = compile_two_body_impact_plan(al, gl, ba_free, bg_rest, [e0_f], tab)
    p_two = compile_two_body_impact_plan(al, gl, ba_free, bg_rest, [e0_f, e1_s], tab)
    np.testing.assert_allclose(_table_amp(p_one, 0), _table_amp(p_two, 0), rtol=1.0e-12)

    # Pass A #8: Strikes straddling a 48 kHz sample boundary (samples 479 & 480) are NOT merged!
    p_bnd = compile_two_body_impact_plan(
        al, wd, ba, bb,
        [ImpactEvent(0.0099996, 1.0, (0.0, 0.0, 0.0)), ImpactEvent(0.0100004, 1.0, (0.0, 0.0, 0.0))],
    )
    assert len(p_bnd.contacts) == 2


def test_codex_ab_rail_padding_reseat_hold_order_and_quadrature_phase(renderer):
    # Pass A #3, #4, #5, #6 & Pass B #1, #2: Rail future hold, padding invariance, re-seating, hold order, quad phase.
    wd = resolve_si_material("hardwood")
    al = resolve_si_material("aluminum")
    punch = BodyGeometrySpec(al.name, "solid_cylinder", 0.318, (0.025, 0.06, 0.025))
    board = BodyGeometrySpec(
        wd.name, "flat_plate", 0.449, (0.24, 0.16, 0.018), 0.018, "rail_supported",
        rail_spacing_m=0.17, rail_radius_m=0.008, fixture_mass_kg=4.87,
        fixture_footprint_m=(0.3, 0.23), fixture_thickness_m=0.008, flexural_modulus_pa=1.2e9,
    )
    # Pass A #4: Future hold starting 80 ms AFTER strike must NOT change strike tau_c_s or modal pickup!
    e_nohold = ImpactEvent(0.01, 0.04, (0.0, 0.0, 0.0), 0.003)
    e_laterhold = replace(e_nohold, load_intervals=((0.080, 0.010, 20.0, 2.0e-6),))
    p1 = compile_two_body_impact_plan(al, wd, punch, board, [e_nohold], resolved_geometry=True)
    p2 = compile_two_body_impact_plan(al, wd, punch, board, [e_laterhold], resolved_geometry=True)
    assert p1.contacts[0].law.tau_c_s == pytest.approx(p2.contacts[0].law.tau_c_s, rel=1.0e-12)
    np.testing.assert_allclose(p1.body_b.per_event_pickup_gains, p2.body_b.per_event_pickup_gains, rtol=1.0e-12)

    # Pass A #5 & Pass B #1: Trailing zero padding on pulses must NOT change held_receiver waveform!
    a1 = np.zeros(2400)
    a2 = np.zeros(2400)
    pulse_short = np.zeros((1, 172))
    pulse_short[0, 48] = 50.0
    pulse_long = np.zeros((1, 330))
    pulse_long[0, 48] = 50.0
    lc.held_receiver(a1, p1, pulse_short, SR)
    lc.held_receiver(a2, p1, pulse_long, SR)
    np.testing.assert_allclose(a1, a2, atol=1.0e-12)

    # Pass A #6: Reversing two overlapping timestamped contacts gives bit-identical held_receiver output!
    c_a = replace(p1.contacts[0], time_s=0.002, load_intervals=((0.0, 0.010, 15.0, 2.0e-6),))
    c_b = replace(p1.contacts[0], time_s=0.005, load_intervals=((0.0, 0.010, 25.0, 2.0e-6),))
    bk2 = replace(p1.body_b, per_event_pickup_gains=np.vstack([p1.body_b.per_event_pickup_gains, p1.body_b.per_event_pickup_gains]))
    p_fwd = replace(p1, body_b=bk2, contacts=(c_a, c_b))
    p_rev = replace(p1, body_b=bk2, contacts=(c_b, c_a))
    pf = np.zeros((2, 120)); pf[0, 48] = 40.0; pf[1, 48] = 60.0
    pr = pf[::-1].copy()
    af, ar = np.zeros(2400), np.zeros(2400)
    lc.held_receiver(af, p_fwd, pf, SR)
    lc.held_receiver(ar, p_rev, pr, SR)
    np.testing.assert_allclose(af, ar, atol=1.0e-12)

    # Pass B #2: Complex Rayleigh quadrature recurrence matches held_receiver phase at sample 0 & quarter-period!
    bk_q = ModalBank(
        np.array([1000.0]), np.array([0.2]), np.array([1.0]), np.array([0.0]),
        np.array([[1.0]]), ("rail_plate",), np.array([0.01]), quadrature_gain=np.array([1.0]),
    )
    c_q = CompiledContact(0.0, 1.0, 1.0, ContactLaw(1e6, 0.0, 1.5, 1e9, 1e-4), 0.0, 0.0, 5000.0, 0.0, ())
    empty_bk = ModalBank(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((1, 0)), (), np.zeros(0))
    plan_q = CompiledImpactPlan(empty_bk, bk_q, (c_q,), 1e-4, punch_mass_kg=1.0)
    imp = np.zeros((1, 8)); imp[0, 0] = float(SR)
    modes_q = np.column_stack((bk_q.frequency_hz, bk_q.rt60_s,
                              bk_q.mass_kg, bk_q.gain_rad))
    y_py = _modal_reference(modes_q, 1, np.array([[1.0]]), np.zeros(64),
                            imp, np.array([0]), 8, 64, SR, np.ones(64),
                            np.array([1.0]))
    y_lc = np.zeros(64)
    lc.held_receiver(y_lc, plan_q, imp, SR)
    # Both start near -1.0 at onset and cross ~0 near sample 12 (quarter cycle of 1 kHz at 48 kHz)!
    assert y_py[0] < -0.9 and y_lc[0] < -0.9
    assert abs(y_py[12]) < 0.15 and abs(y_lc[12]) < 0.15


def test_codex_b_seam_rolling_drawer_granular_film_slosh_and_layer4(renderer):
    n = 4800
    # Pass B #3: Dual-panel seam uses each panel's OWN friction mu!
    def _seam_obs(mu_pair):
        return CausalSceneObservation(
            "planar_guided_slide", 0.1, n, 7, slide_submode="seam_cross",
            primary_material="hardwood", secondary_material="hardwood",
            specimen_dims_m=(0.06, 0.04, 0.02), support_dims_m=(0.30, 0.16, 0.015),
            mass_kg=0.2, contact_mu=mu_pair[0],
            load_n_48k=np.full(n, 10.0), slip_speed_48k=np.full(n, 0.2),
            seam_panel_materials=("hardwood", "aluminum"),
            seam_panel_mu=mu_pair,
            seam_state_48k=np.r_[np.zeros(n // 2, dtype=np.int8), np.ones(n // 2, dtype=np.int8)],
        )
    y_35_0, _ = renderer.render_mono_48k(_seam_obs((0.35, 0.0)))
    y_0_35, _ = renderer.render_mono_48k(_seam_obs((0.0, 0.35)))
    # After panel 0 resonant tail decays (25 ms), frictionless panel 1 emits near-zero energy (was 0.0223 RMS!).
    assert float(np.sqrt(np.mean(y_35_0[n // 2 + 1200 :] ** 2))) < 1.0e-6
    assert float(np.sqrt(np.mean(y_0_35[n // 2 + 1200 :] ** 2))) > 1.0e-3

    # Pass B Other #2: Providing exact power channel does NOT silence pure-slip rolling!
    obs_ps = CausalSceneObservation(
        "solid_sphere_roll_collide", 0.1, n, 7,
        primary_material="glass", secondary_material="hardwood",
        mass_kg=0.05, rolling_radius_m=0.02, contact_mu=0.25,
        load_n_48k=np.ones(n), travel_speed_48k=np.zeros(n),
        slip_speed_48k=np.full(n, 0.2), power_w_48k=np.full(n, 0.05),
    )
    y_ps, _ = renderer.render_mono_48k(obs_ps)
    assert float(np.max(np.abs(y_ps))) > 1.0e-4

    # Pass B Other #7: 0.2 J glass-grain packet stays strictly below 0.85 at BOTH 48 kHz and 24 kHz!
    obs_hot = CausalSceneObservation(
        "granular_flow", 0.15, 7200, 5, granular_submode="shake_pour",
        primary_material="glass", secondary_material="hardwood",
        support_dims_m=(0.12, 0.108, 0.001),
        events=[DiscreteStrikeEvent(0.02, 0.2, 2.0, event_role="grain")],
    )
    y_hot, _ = renderer.render_mono_48k(obs_hot)
    assert max(float(np.max(np.abs(y_hot))), float(np.max(np.abs(resample_poly(y_hot, 1, 2))))) < 0.85

    # Pass B #4: Future withdrawal work never alters earlier film_drain samples!
    pw1 = np.zeros(1000); pw1[:30] = 0.22
    pw2 = pw1.copy(); pw2[500:] = 0.044
    o_f1 = CausalSceneObservation("fluid_basin_stir", 1000 / SR, 1000, 1, fluid_submode="viscous_lift",
                                  primary_material="water", mass_kg=0.01, specimen_dims_m=(0.30, 0.30, 0.002), power_w_48k=pw1)
    o_f2 = replace(o_f1, power_w_48k=pw2)
    f1, _ = dc.film_drain(o_f1, SR)
    f2, _ = dc.film_drain(o_f2, SR)
    np.testing.assert_array_equal(f1[:450], f2[:450])

    # Pass B Other #9: High-occupancy grain RNG prefix is strictly invariant to suffix occupancy!
    rate1 = np.full(480, 1.0e11)
    rate2 = rate1.copy(); rate2[240:] = 48000.0
    o_hi1 = CausalSceneObservation("granular_flow", 0.01, 480, 3, granular_submode="mineral_pour",
                                   primary_material="bean_grain", secondary_material="glass",
                                   power_w_48k=np.full(480, 0.01), grain_rate_hz_48k=rate1)
    o_hi2 = replace(o_hi1, grain_rate_hz_48k=rate2)
    b_hi1, _, _ = dc.render_grains(o_hi1, SR, GLOBAL_MIC_GAIN)
    b_hi2, _, _ = dc.render_grains(o_hi2, SR, GLOBAL_MIC_GAIN)
    np.testing.assert_array_equal(b_hi1[:240], b_hi2[:240])

    # Pass B Other #10: Protected dry energy never generates earlier wet texture; float64 dry preserved!
    supp = WorldSonusFluidSupplement()
    phys64 = np.zeros(n, dtype=np.float64)
    phys64[2400:2500] = 0.5  # inside set_down protected dry window!
    obs_l4 = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 1, fluid_submode="stir",
        power_w_48k=np.full(n, 0.05), submerged_mask_48k=np.ones(n, dtype=bool),
        events=[DiscreteStrikeEvent(2450 / SR, 0.01, event_role="set_down")],
    )
    out64 = supp.blend(phys64, np.random.default_rng(1).standard_normal(n), obs_l4)
    assert out64.dtype == np.float64
    np.testing.assert_array_equal(out64, phys64)


def test_codex_a_geometry_usd_rail_axis_and_release_materials(tmp_path):
    # Pass A: Quoted USD text ignored; parent variant does not leak to child; rotated cylinder mass invariant!
    usda_str = (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        'def Cube "Box" {\n'
        '    string note = "physics:mass = 90"\n'
        '    float physics:mass = 0.1\n'
        '    double size = 0.1\n'
        '}\n'
    )
    p_str = tmp_path / "str.usda"
    p_str.write_text(usda_str, encoding="utf-8")
    assert ug.read_asset(p_str)["mass_kg"] == pytest.approx(0.1)

    usda_var = (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        'def Xform "P" ( variants = { string choice = "big" } ) {\n'
        '    def Cube "C" {\n'
        '        double size = 1.0\n'
        '        variantSet "choice" = {\n'
        '            "big" { def Cube "Huge" { double size = 42.0 } }\n'
        '        }\n'
        '    }\n'
        '}\n'
    )
    p_var = tmp_path / "var.usda"
    p_var.write_text(usda_var, encoding="utf-8")
    assert max(ug.read_asset(p_var)["dims_m"]) == pytest.approx(1.0)

    usda_cyl0 = '#usda 1.0\n(\n    metersPerUnit = 1\n)\ndef Cylinder "C" {\n    double radius = 0.01\n    double height = 0.1\n}\n'
    usda_cyl45 = (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        'def Cylinder "C" {\n'
        '    double radius = 0.01\n'
        '    double height = 0.1\n'
        '    float xformOp:rotateZ = 45\n'
        '    uniform token[] xformOpOrder = ["xformOp:rotateZ"]\n'
        '}\n'
    )
    (tmp_path / "c0.usda").write_text(usda_cyl0, encoding="utf-8")
    (tmp_path / "c45.usda").write_text(usda_cyl45, encoding="utf-8")
    b0 = ug.read_asset(tmp_path / "c0.usda")
    b45 = ug.read_asset(tmp_path / "c45.usda")
    b0["density_kg_m3"] = 1000.0
    b45["density_kg_m3"] = 1000.0
    m0 = eg._infer_solid_mass_kg(b0, b0["dims_m"], "solid_cylinder", None, "steel")
    m45 = eg._infer_solid_mass_kg(b45, b45["dims_m"], "solid_cylinder", None, "steel")
    assert m0 == pytest.approx(math.pi * 0.01 ** 2 * 0.1 * 1000.0, rel=1e-6)
    assert m45 == pytest.approx(m0, rel=1e-6)

    # Pass A: Rail separated along Y (0.22 m on a 0.20 x 0.30 m board) compiles cleanly inside board!
    wd = resolve_si_material("hardwood")
    board_y = BodyGeometrySpec(wd.name, "flat_plate", 0.5, (0.20, 0.30, 0.018), 0.018, "rail_supported", rail_spacing_m=0.22, rail_sep_axis=1)
    bk_y = compile_body_resonator(wd, board_y, None, [(0.0, 0.0, 0.0)])
    assert len(bk_y.frequency_hz) > 0 and np.all(np.isfinite(bk_y.frequency_hz))

    # Pass A: release_materials underscores & non-borrowing across "bowl and spoon"!
    h1 = release_materials.material_hints("An elastic_rubber ball hits a stainless_steel block")
    assert h1.get("source") == "elastic_rubber" and h1.get("target") == "stainless_steel"
    h2 = release_materials.material_hints("A glass bowl and spoon")
    assert h2.get("receiver") == "glass" and "source" not in h2


def test_usd_geometry_large_mesh_fast_path(tmp_path):
    """Verify fast np.fromstring / C-regex USDA parsing matches exact semantics on large meshes."""
    import time

    # 1) Large valid tuple list (>4096 chars) uses fast path cleanly.
    big_pts = ", ".join(f"({i * 0.001:.4f}, {-i * 0.0005:.4f}, 0.5)" for i in range(400))
    arr = ug.numbers(big_pts)
    assert arr.shape == (1200,)
    assert arr[-3] == pytest.approx(0.399, abs=1e-6)
    assert arr[-1] == pytest.approx(0.5, abs=1e-6)

    # 2) Large string with non-numeric token in the middle MUST NOT truncate silently.
    mixed = ("1.0, 2.0, " * 300) + "foo " + ("3.0, 4.0, " * 300)
    arr_mixed = ug.numbers(mixed)
    assert arr_mixed.shape == (1200,)
    assert arr_mixed[0] == 1.0 and arr_mixed[-1] == 4.0

    # 3) Large USDA text (>8192 chars) with multiline attr AND quoted decoy attr.
    pad = "\n".join(f"# comment line {i}" for i in range(400))
    usda_large = (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        f'{pad}\n'
        'def Mesh "BigMesh" {\n'
        '    string customNote = "physics:mass = 999.0"\n'
        '    float physics:mass =\n'
        '        2.75\n'
        f'    point3f[] points = [{big_pts}, (1.0, 2.0, 3.0)]\n'
        '}\n'
    )
    p = tmp_path / "big.usda"
    p.write_text(usda_large, encoding="utf-8")
    t0 = time.perf_counter()
    info = ug.read_asset(p)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert info["mass_kg"] == pytest.approx(2.75)
    assert info["dims_m"][0] == pytest.approx(1.0, abs=1e-5)
    assert info["dims_m"][2] == pytest.approx(2.5, abs=1e-5)


def test_stage4_regression_fixes(tmp_path):
    """Pin all 7 physics/routing regressions caught during the Stage 4 364-clip diff audit."""
    from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc

    # 1) Resonant stored-energy panel_radiation in compile_two_body_slide_plan (edge_contact=True)
    #    must match radiation / (radiation + internal), NOT ~1e-4 first-pass impedance transmission.
    alu = resolve_si_material("aluminum")
    stl = resolve_si_material("steel")
    blade = BodyGeometrySpec("aluminum", "solid_block", 0.08, (0.12, 0.04, 0.002), 0.002, contact_radius_m=0.001)
    plate = BodyGeometrySpec("steel", "flat_plate", 1.2, (0.30, 0.30, 0.002), 0.002, "table_resting")
    plan_edge = compile_two_body_slide_plan(alu, stl, blade, plate, 0.35, guided=True, edge_contact=True)
    eff = panel_radiation(stl, (0.30, 0.30, 0.002), 1.2, plan_edge.cutoff_hz)
    assert eff > 0.05
    assert dc.panel_radiation is panel_radiation
    assert plan_edge.edge_pressure_per_sqrt_w > 0.2

    # 2) Global scene cfg_doc['contact_kd'] must NOT leak into audio pairs lacking selector kd.
    drv_foam = tmp_path / "foam_driver.npz"
    t = np.linspace(0.0, 1.0, 31)
    np.savez(drv_foam, times=t, power_w=np.full_like(t, 0.05), event_energy_j=np.zeros_like(t))
    cfg_p = tmp_path / "A_config.json"
    cfg_p.write_text(json.dumps({
        "contact_kd": 320.0,
        "contact_materials": {"*/AudioSupport/*": {"mu": 0.35}},
        "scene": {"specimen": {"spawn": {"size": [0.04, 0.04, 0.06]}}, "support": {"spawn": {"size": [0.2, 0.2, 0.02]}}},
    }), encoding="utf-8")
    row_foam = {
        "driver": str(drv_foam),
        "scene_channels": [["deform", ["open-cell body", "compressing contact"]]],
        "evidence_files": {"config_json": str(cfg_p)},
    }
    obs_foam = extract_scene_observation(row_foam, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert obs_foam.soft_submode == "open_cell_foam"
    assert obs_foam.contact_kd is None

    # 3) Bare impact channels with ceramic+press route to porcelain_crush, NOT solid_block_slide_impact.
    drv_crush = tmp_path / "crush_driver.npz"
    ee_c = np.zeros_like(t)
    ee_c[10] = 0.01
    ee_c[20] = 0.015
    np.savez(drv_crush, times=t, power_w=np.full_like(t, 0.02), event_energy_j=ee_c)
    row_crush = {"driver": str(drv_crush), "scene_channels": [["impact", ["ceramic", "press"]]]}
    obs_crush = extract_scene_observation(row_crush, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert obs_crush.mechanism_kind == "soft_deform_fracture" and obs_crush.soft_submode == "porcelain_crush"

    # 4) Bare steel block onto bare basin routes to dry empty-vessel impact (ceramic), NOT wood_medium.
    drv_basin = tmp_path / "basin_driver.npz"
    np.savez(drv_basin, times=t, power_w=np.zeros_like(t), event_energy_j=ee_c)
    row_basin = {"driver": str(drv_basin), "scene_channels": [["impact", ["steel block", "bare basin"]]]}
    obs_basin = extract_scene_observation(row_basin, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert obs_basin.mechanism_kind == "solid_block_slide_impact" and obs_basin.secondary_material == "ceramic"

    # 5) Granular wood_soft_2 with discrete coarse beads (no funnel) routes to scoop, NOT fine_funnel.
    drv_sc = tmp_path / "scoop_driver.npz"
    np.savez(drv_sc, times=t, power_w=np.full_like(t, 0.1), event_energy_j=ee_c)
    row_sc = {"driver": str(drv_sc), "scene_channels": [["granular", ["wood_soft_2", "wood_soft"]]]}
    obs_sc = extract_scene_observation(row_sc, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert obs_sc.mechanism_kind == "granular_flow" and obs_sc.granular_submode == "scoop"

    # 6) Causal fluid classification by immutable body aspect: vertical rod -> stir, flat paddle -> surface_slap.
    drv_fl = tmp_path / "fl_driver.npz"
    np.savez(drv_fl, times=t, power_w=np.full_like(t, 0.08), event_energy_j=ee_c)
    cfg_rod = tmp_path / "rod_config.json"
    cfg_rod.write_text(json.dumps({"scene": {"specimen": {"spawn": {"size": [0.035, 0.035, 0.14]}}, "support": {"spawn": {"size": [0.19, 0.19, 0.08]}}}}), encoding="utf-8")
    obs_rod = extract_scene_observation(
        {"driver": str(drv_fl), "scene_channels": [["fluid", ["liquid", "receiver"]], ["impact", ["liquid", "receiver"]]], "evidence_files": {"config_json": str(cfg_rod)}},
        {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0,
    )
    assert obs_rod.mechanism_kind == "fluid_basin_stir" and obs_rod.fluid_submode == "stir"

    cfg_pad = tmp_path / "pad_config.json"
    cfg_pad.write_text(json.dumps({"scene": {"specimen": {"spawn": {"size": [0.06, 0.06, 0.012]}}, "support": {"spawn": {"size": [0.19, 0.19, 0.08]}}}}), encoding="utf-8")
    obs_pad = extract_scene_observation(
        {"driver": str(drv_fl), "scene_channels": [["fluid", ["liquid", "receiver"]], ["impact", ["liquid", "receiver"]]], "evidence_files": {"config_json": str(cfg_pad)}},
        {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0,
    )
    assert obs_pad.mechanism_kind == "fluid_basin_stir" and obs_pad.fluid_submode == "surface_slap"

    # 7) Tall USD vessel mesh (no Cube/Cylinder primitive) uses vessel_floor_thickness_m in render_grains.
    ev_g = [DiscreteStrikeEvent(0.1, 0.002, event_role="grain")]
    obs_usd_basin = CausalSceneObservation(
        "granular_flow", 0.3, int(0.3 * SR), 7, granular_submode="block_drop",
        primary_material="mineral_stone", secondary_material="steel",
        support_dims_m=(0.192, 0.192, 0.083), vessel_floor_thickness_m=0.003,
        scene_bodies={"support": {"asset": "basin.usda", "basis": "usda", "shape": "solid_block", "primitives": ("Mesh",), "dims_m": (0.192, 0.192, 0.083)}},
        power_w_48k=np.full(int(0.3 * SR), 0.002), events=ev_g,
    )
    obs_solid_cube = replace(obs_usd_basin, scene_bodies={"support": {"basis": "config", "shape": "solid_block", "primitives": ("Cube",), "dims_m": (0.192, 0.192, 0.083)}})
    y_basin, _, meta_b = dc.render_grains(obs_usd_basin, SR, 0.186)
    y_cube, _, meta_c = dc.render_grains(obs_solid_cube, SR, 0.186)
    # Tall USD vessel uses 3mm floor gauge (much higher cutoff than 83mm solid cube!).
    assert meta_b["grain_cutoff_hz"] > 1.5 * meta_c["grain_cutoff_hz"]


def test_stage4_ear_audit_fixes(tmp_path):
    """Pin all 4 Stage 4 side-by-side ear-audit fixes:
    1) Joint sidecar reads metadata.fps (30 Hz) & gates hinge rest decay tail (no 45 kN spikes).
    2) Nested child-subtree contact selector (*/AudioRoller/AudioSpecimen/*) resolves contact_kd.
    3) Brittle porcelain crush with fracture trajectory never double-counts strain work into power_w_48k.
    4) Sparse granular bed shear blends continuous micro-rearrangement so sum(occ)~0.25 never drops to 0.
    """
    from dataclasses import replace
    import json
    from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc, evidence_geometry as eg
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
        DiscreteStrikeEvent,
    )
    from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
    from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
        extract_scene_observation,
    )

    # 1) Joint sidecar metadata.fps = 30.0 & hinge rest tail gating
    n_f = 90  # 3.0s at 30 fps
    t30 = np.arange(n_f, dtype=np.float64) / 30.0
    sv = np.concatenate([
        np.full(35, -0.10),
        np.full(40, +0.10),
        1.0e-6 * (0.7 ** np.arange(15)),  # solver decay tail at rest
    ])
    pw = np.full(n_f, 1.0e-3)
    drv_h = tmp_path / "hinge_driver.npz"
    jnt_h = tmp_path / "hinge_joint.npz"
    np.savez(drv_h, times=t30, power_w=pw, event_energy_j=np.zeros(n_f))
    np.savez(jnt_h, signed_velocity=sv, metadata=json.dumps({"fps": 30.0, "frames": n_f}))
    obs_h = extract_scene_observation(
        {"driver": str(drv_h), "joint_npz_path": str(jnt_h), "scene_channels": [["joint", ["hinge", "door"]]]},
        {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 3.0,
    )
    assert obs_h.joint_submode == "hinge"
    # At t = 2.0s (frame 60 at 30 fps), closing stroke is still active (would have ended at 1.5s if read as 60 fps!).
    assert abs(obs_h.slip_speed_48k[int(2.0 * SR)]) > 1.0e-4
    # During rest tail (t = 2.7s, frame 81), hinge is stopped and load_n_48k MUST be 0 (not 45,000 N!).
    assert obs_h.load_n_48k[int(2.7 * SR)] == 0.0
    assert float(np.max(obs_h.load_n_48k)) < 50.0

    # 2) Nested child-subtree selector */AudioRoller/AudioSpecimen/*
    bodies = {
        "specimen": {"prim": "AudioRoller", "prim_path": "{ENV_REGEX_NS}/AudioRoller"},
        "support": {"prim": "AudioSupport", "prim_path": "{ENV_REGEX_NS}/AudioSupport"},
    }
    entries = {
        "*/AudioRoller/AudioSpecimen/*": {"kd": 1000.0, "mu": 0.6, "priority": 3},
        "*/AudioSupport/*": {"mu": 0.35, "priority": 2},
    }
    params = eg.contact_parameters(entries, ("specimen", "support"), bodies)
    assert params["contact_mu"] == pytest.approx(0.35)
    assert params["contact_kd"] == pytest.approx(1000.0)
    # Unrelated parent prefix must still be rejected.
    bad_entries = {"*/OtherParent/AudioRoller/AudioSpecimen/*": {"kd": 9999.0}}
    assert "contact_kd" not in eg.contact_parameters(bad_entries, ("specimen", "support"), bodies)

    # 3) Porcelain crush with fracture trajectory zeroes power_w_48k so work isn't double-counted.
    import hashlib
    t_c = np.arange(60, dtype=np.float64) / 30.0
    pw_c = np.where((t_c >= 0.5) & (t_c <= 1.2), 0.05, 0.0)
    drv_c = tmp_path / "porcelain_driver.npz"
    src_dir = tmp_path / "sources"
    src_dir.mkdir(exist_ok=True)
    traj_c = src_dir / "porcelain_traj.json"
    traj_bytes = json.dumps({
        "samples": [
            {"time_s": float(ti), "state": {"fracture": 0.0 if ti < 0.9 else (0.6 if ti < 1.2 else 1.0), "no_contact": False}}
            for ti in t_c
        ]
    }).encode("utf-8")
    traj_c.write_bytes(traj_bytes)
    sha_c = hashlib.sha256(traj_bytes).hexdigest()
    np.savez(drv_c, times=t_c, power_w=pw_c, event_energy_j=np.zeros(60), physical_source_sha256=np.array(sha_c))
    obs_c = extract_scene_observation(
        {
            "driver": str(drv_c),
            "scene_channels": [["impact", ["ceramic", "press"]]],
        },
        {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 2.0,
    )
    assert obs_c.soft_submode == "porcelain_crush"
    assert len(obs_c.events) == 2
    assert sum(e.energy_j for e in obs_c.events) > 0.02
    assert float(np.max(np.abs(obs_c.power_w_48k))) == 0.0

    # 4) Sparse granular bed shear never drops to exact zero across 10 seeds and stays strictly causal.
    n_s = int(0.5 * SR)
    pw_sparse = np.zeros(n_s, dtype=np.float64)
    pw_sparse[4800:12000] = 3.0e-4  # ~4.5e-5 J total -> sum(occ) ~ 0.25 on 8 mm wood beads
    for s_i in range(10):
        obs_g = CausalSceneObservation(
            "granular_flow", 0.5, n_s, seed=100 + s_i, granular_submode="block_drop",
            primary_material="wood_medium", secondary_material="ceramic",
            grain_radius_m=0.008, grain_mass_kg=0.0015,
            support_dims_m=(0.18, 0.18, 0.003), vessel_floor_thickness_m=0.003,
            power_w_48k=pw_sparse,
        )
        bed, _, _ = dc.render_grains(obs_g, SR, 0.186)
        assert float(np.sum(bed ** 2)) > 0.0
        assert float(np.max(np.abs(bed[:4800]))) == 0.0
    # Causality check: changing suffix power never alters prefix samples.
    pw_sparse2 = pw_sparse.copy()
    pw_sparse2[12000:] = 0.05
    obs_g1 = CausalSceneObservation(
        "granular_flow", 0.5, n_s, seed=42, granular_submode="block_drop",
        primary_material="wood_medium", secondary_material="ceramic",
        grain_radius_m=0.008, grain_mass_kg=0.0015,
        support_dims_m=(0.18, 0.18, 0.003), vessel_floor_thickness_m=0.003,
        power_w_48k=pw_sparse,
    )
    bed1, _, _ = dc.render_grains(obs_g1, SR, 0.186)
    bed2, _, _ = dc.render_grains(replace(obs_g1, power_w_48k=pw_sparse2), SR, 0.186)
    np.testing.assert_array_equal(bed1[:12000], bed2[:12000])




