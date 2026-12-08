"""Renderer stability, causal prefixes, distributed contact and the fluid supplement."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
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
    select_fluid_supplement_prompt,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from test_physical_plan_gates import observation, renderer


def test_m4_p2_resonator_unconditional_stability_and_pure_slip_rolling(renderer):
    # Bug M4-11: High-kd steel-on-steel guided slide (previously Q=0.6 -> |z|=1.307 -> NaN within 1600 samples).
    n = 4800
    obs = CausalSceneObservation(
        "planar_guided_slide", 0.1, n, 42,
        primary_material="steel", secondary_material="steel",
        slide_submode="planar",
        primary_shape="solid_block", secondary_shape="flat_plate",
        primary_dims_m=(0.04, 0.04, 0.02), secondary_dims_m=(0.08, 0.064, 0.003),
        specimen_dims_m=(0.04, 0.04, 0.02), support_dims_m=(0.08, 0.064, 0.003),
        mass_kg=0.25, target_mass_kg=0.12, contact_kd=32000.0, contact_mu=0.2,
        scene_bodies={"specimen": {"dims_m": (0.04, 0.04, 0.02)}, "support": {"dims_m": (0.08, 0.064, 0.003)}},
        load_n_48k=np.ones(n), slip_speed_48k=np.full(n, 0.1),
    )
    y, _ = renderer.render_mono_48k(obs)
    assert np.all(np.isfinite(y))
    assert float(np.max(np.abs(y))) > 0.0

    # Bug M4-14: Pure-slip rolling at zero center travel must NOT return silence.
    obs_slip = CausalSceneObservation(
        "solid_sphere_roll_collide", 0.1, n, 7,
        primary_material="glass", secondary_material="hardwood",
        mass_kg=0.05, rolling_radius_m=0.02, contact_mu=0.25,
        load_n_48k=np.ones(n), travel_speed_48k=np.zeros(n), slip_speed_48k=np.full(n, 0.2),
    )
    y_slip, _ = renderer.render_mono_48k(obs_slip)
    assert np.all(np.isfinite(y_slip)) and float(np.max(np.abs(y_slip))) > 1.0e-5


def test_m4_p1_causal_rail_prefix_modal_energy_bound_and_drawer_headroom(renderer):
    # Bug M4-1: Appending a held strike at 70 ms must NOT alter an earlier free strike at 12 ms!
    obs_base = observation(
        "wood", points=[(-0.0002, 0.0, 0.04)], mass_kg=0.318086, target_mass_kg=0.44928,
        energy=0.0029426, velocity=0.04001, primary_shape="solid_cylinder",
        secondary_shape="flat_plate", primary_dims_m=(0.025, 0.06, 0.025),
        secondary_dims_m=(0.24, 0.16, 0.018), support_boundary_b="rail_supported",
        support_table_material="hardwood", table_dims_m=(1.2, 0.8, 0.05),
        primary_geometry_basis="physical_spec", secondary_geometry_basis="physical_spec",
        support_flexural_modulus_pa=1.2e9, rail_spacing_m=0.17, rail_radius_m=0.008,
        fixture_mass_kg=4.87, fixture_footprint_m=(0.3, 0.23), fixture_thickness_m=0.008,
        fixture_offset_m=(0.0, 0.1), reduced_contact_radius_m=0.018,
    )
    ev0 = replace(obs_base.events[0], time_s=0.012)
    ev1 = replace(ev0, time_s=0.070, load_intervals=((0.0, 0.0035, 19.53, 2.45e-6),))
    o_free = replace(obs_base, primary_material="aluminum", secondary_material="hardwood", events=[ev0])
    o_both = replace(o_free, events=[ev0, ev1])
    y_free, _ = renderer.render_mono_48k(o_free)
    y_both, _ = renderer.render_mono_48k(o_both)
    cut = int(0.069 * SR)
    np.testing.assert_allclose(y_free[:cut], y_both[:cut], atol=1.0e-6, rtol=1.0e-5)

    # Bug M4-2, M4-8, M4-9, M4-10: _render_modal_impacts passivity, per-event row, pre-clip rejection.
    wood = resolve_si_material("hardwood")
    thin = BodyGeometrySpec(wood.name, "flat_plate", wood.density_kg_m3 * 0.23 * 0.18 * 0.0001, (0.23, 0.18, 0.0001), 0.0001)
    bk = compile_body_resonator(wood, thin)
    ev_thin = DiscreteStrikeEvent(0.01, 1.0e-5, tau_c_s=0.0003)
    y_thin = PBRPhysicalRenderer._render_modal_impacts(bk, [ev_thin], SR, 1.0, wood, wood)
    e_rad = 4.0 * math.pi * float(np.sum(y_thin ** 2)) / (SR * AIR_IMPEDANCE * GLOBAL_MIC_GAIN ** 2)
    assert e_rad <= 1.0e-5 * 1.15  # Was 2.923 * 1e-5 before passivity bound!

    # Per-event pickup row [[1.0], [0.0]] silences second event; pre-clip event rejected.
    bk1 = ModalBank(np.array([500.0]), np.array([0.05]), np.array([0.1]), np.array([1.0]),
                       np.array([[1.0], [0.0]]), ("m",), np.array([0.01]))
    y_rows = PBRPhysicalRenderer._render_modal_impacts(
        bk1, [DiscreteStrikeEvent(0.01, 1e-4), DiscreteStrikeEvent(0.05, 1e-4)], 4800, 0.1, wood, wood, include_direct=False
    )
    y_first_only = PBRPhysicalRenderer._render_modal_impacts(
        bk1, [DiscreteStrikeEvent(0.01, 1e-4)], 4800, 0.1, wood, wood, include_direct=False
    )
    np.testing.assert_allclose(y_rows, y_first_only, atol=1.0e-12)
    y_pre = PBRPhysicalRenderer._render_modal_impacts(bk1, [DiscreteStrikeEvent(-0.25 / SR, 1e-3)], 480, 0.1, wood, wood)
    assert float(np.max(np.abs(y_pre))) == 0.0

    # Bug M4-5 & M4-6: Drawer headroom + float32 dtype; fixed open_cyl_vessel & solid_sphere geometry.
    n_d = 4800
    obs_dr = CausalSceneObservation(
        "joint_lugre_and_seal", 0.1, n_d, 11, joint_submode="wood_drawer",
        primary_material="hardwood", secondary_material="hardwood",
        specimen_dims_m=(0.3, 0.25, 0.1), mass_kg=1.0, contact_mu=0.35,
        load_n_48k=np.full(n_d, 100.0), slip_speed_48k=np.full(n_d, 0.12),
    )
    y_dr, _ = renderer.render_mono_48k(obs_dr)
    assert y_dr.dtype == np.float32 and float(np.max(np.abs(y_dr))) < 0.96

    obs_geo = CausalSceneObservation(
        "open_vessel_chime", 0.1, 4800, 1,
        primary_material="steel", secondary_material="aluminum",
        primary_shape="solid_sphere", secondary_shape="open_cyl_vessel",
        primary_radius_m=0.02, mass_kg=0.1,
        secondary_dims_m=(0.04, 0.10, 0.002), secondary_is_static=True, target_mass_kg=None,
    )
    a_g, b_g, _ = PBRPhysicalRenderer._contact_geometry(obs_geo)
    assert a_g.dims_m == pytest.approx((0.02, 0.02, 0.02))
    assert b_g.is_static is True


def test_m4_lugre_validation_zero_mu_cantilever_front_and_band_filter(renderer):
    # Bug M4-17 & M4-18: LuGre rejects mismatched arrays; exact mu=0 returns silence.
    with pytest.raises(ValueError):
        renderer._call_lugre_c([500.0, 900.0], [0.05], [0.1], [1.0], "steel", np.zeros(10), np.zeros(10), 1, 0.2)
    with pytest.raises(ValueError):
        renderer._call_lugre_c([500.0], [0.05], [0.1], [1.0], "steel", np.zeros(10), np.zeros(8), 1, 0.2)
    z_out = renderer._call_lugre_c([800.0], [0.02], [0.01], [1.0], "steel", np.full(480, 0.1), np.ones(480), 1, 0.0)
    assert float(np.max(np.abs(z_out))) == 0.0

    # Bug M4-20: Empty cantilever modal bank still emits independent release front.
    obs_cant = CausalSceneObservation(
        "joint_lugre_and_seal", 0.1, 4800, 1, joint_submode="cantilever_pluck",
        primary_material="steel", secondary_material="hardwood",
        beam_dims_m=(0.01, 0.008, 0.007), mass_kg=0.004,
        events=[DiscreteStrikeEvent(0.01, 0.01)],
    )
    y_cant, meta_c = renderer.render_mono_48k(obs_cant)
    assert meta_c["modes_hz"] == []
    assert float(np.max(np.abs(y_cant))) > 1.0e-4

    # Bug M4-21: Narrowband filter (1000, 1001) Hz stays unit-energy (~0 dB, NOT +79.6 dB!).
    imp = np.zeros(8 * SR)
    imp[0] = 1.0
    h_nb = dc.band_filter(imp, (1000.0, 1001.0), SR)
    gain_db = 20.0 * math.log10(float(np.linalg.norm(h_nb)))
    assert abs(gain_db) < 0.2

    # Bug M4-8: driven_modes damped-velocity Green function integrates to ~0 (zero DC bias).
    bk_dc = ModalBank(np.array([100.0]), np.array([0.01]), np.array([0.1]), np.array([1.0]),
                         np.array([[1.0]]), ("m",), np.array([0.05]))
    imp_s = np.zeros(4800)
    imp_s[0] = 1.0
    y_dm = dc.driven_modes(imp_s, bk_dc, SR)
    assert abs(float(np.sum(y_dm)) / SR) < 1.0e-4


def test_m4_soft_fracture_and_coincident_energy_conservation(renderer):
    # Bug M4-19: cardboard vs paper produces distinct tear waveforms.
    n = 4800
    obs_pap = CausalSceneObservation(
        "soft_deform_fracture", 0.1, n, 7, soft_submode="paper_tear",
        primary_material="paper", power_w_48k=np.full(n, 0.008),
    )
    obs_crd = replace(obs_pap, primary_material="cardboard")
    y_pap, _ = renderer.render_mono_48k(obs_pap)
    y_crd, _ = renderer.render_mono_48k(obs_crd)
    assert not np.allclose(y_pap, y_crd)

    # Bug M4-22: open_cell_foam with .02 W and all-zero slip_speed_48k is NOT silenced.
    obs_foam = CausalSceneObservation(
        "soft_deform_fracture", 0.1, n, 3, soft_submode="open_cell_foam",
        primary_material="open_cell_foam", secondary_material="hardwood",
        power_w_48k=np.full(n, 0.02), slip_speed_48k=np.zeros(n),
    )
    y_foam, _ = renderer.render_mono_48k(obs_foam)
    assert float(np.max(np.abs(y_foam))) > 1.0e-3

    # Bug M4-24: Splitting 1e-5 J into two 5e-6 J coincident events preserves exact 1.0x energy!
    o1 = CausalSceneObservation(
        "soft_deform_fracture", 0.1, n, 5, soft_submode="adhesive_peel",
        events=[DiscreteStrikeEvent(0.02, 1.0e-5)],
    )
    o2 = replace(o1, events=[DiscreteStrikeEvent(0.02, 5.0e-6), DiscreteStrikeEvent(0.02, 5.0e-6)])
    y1, _ = renderer.render_mono_48k(o1)
    y2, _ = renderer.render_mono_48k(o2)
    np.testing.assert_allclose(y1, y2, rtol=1.0e-5, atol=1.0e-7)


def test_m4_fluid_and_granular_fixes(renderer):
    # Bug M4-25 & M4-27: Unsorted droplets are sorted chronologically before native call; buffer mismatch raises.
    import ctypes as C
    from pathlib import Path
    n = 4800
    captured = {}

    class _FluidStub:
        def sdt_pbr_render_fluid_stir(
            self, pw, apw, mod, brate, ffrac,
            min_r, max_r, exp_r, rise_f, visc_cst, shear_g, bub_g,
            cup_h, cup_r, cup_q, cup_mix, p_dt, p_dr, p_da, n_drops,
            seed, sr, p_out, n_samp,
        ):
            k = int(n_drops.value)
            captured["times"] = [float(p_dt[i]) for i in range(k)]
            captured["radii"] = [float(p_dr[i]) for i in range(k)]
            captured["amps"] = [float(p_da[i]) for i in range(k)]
            out_arr = np.ctypeslib.as_array(p_out, shape=(int(n_samp.value),))
            for t_d, a_d in zip(captured["times"], captured["amps"]):
                idx = int(round(t_d * float(sr.value)))
                if 0 <= idx < len(out_arr):
                    out_arr[idx] += a_d
            return 0

    fluid_renderer = object.__new__(PBRPhysicalRenderer)
    fluid_renderer.lib = renderer.lib
    fluid_renderer.sdt_so = _FluidStub()
    obs_fl = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 9, fluid_submode="object_drop",
        primary_material="water", secondary_material="ceramic",
        droplet_events=[(0.075, 0.003, 0.2), (0.010, 0.002, 0.1)],
    )
    y_fl, _ = fluid_renderer.render_mono_48k(obs_fl)
    assert captured["times"] == pytest.approx([0.010, 0.075])
    assert captured["radii"] == pytest.approx([0.002, 0.003])
    assert captured["amps"] == pytest.approx([0.1, 0.2])
    first_nz = int(np.flatnonzero(np.abs(y_fl) > 1.0e-6)[0])
    assert first_nz < 600  # Was 3601 before droplet sorting!
    with pytest.raises(ValueError):
        fluid_renderer._call_fluid_c(
            np.zeros(n), np.zeros(100), np.zeros(0), np.zeros(0), np.zeros(0),
            0.001, 0.004, 1.8, 0.14, 1.05, 1.0, 1.0, 0.12, 0.04, 3.2, 0.0, [], 1, n_samples=n,
        )

    # Also verify against compiled native library if present in workspace.
    root = Path(__file__).resolve().parents[1]
    for cand in (root / "build" / "libsdt_pbr_fluid.so", root / ".pytest_cache" / "native66" / "pbr.dll"):
        if cand.exists():
            real_r = PBRPhysicalRenderer(renderer.lib, cand)
            y_real, _ = real_r.render_mono_48k(obs_fl)
            nz_real = int(np.flatnonzero(np.abs(y_real) > 1.0e-6)[0])
            assert nz_real < 600
            break

    # Bug M4-28: viscous_lift mixes discrete water_slap & droplet_events even with zero continuous power.
    obs_vl = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 9, fluid_submode="viscous_lift",
        primary_material="water", secondary_material="ceramic",
        events=[DiscreteStrikeEvent(0.02, 0.005, event_role="water_slap")],
    )
    y_vl, _ = renderer.render_mono_48k(obs_vl)
    assert float(np.max(np.abs(y_vl))) > 1.0e-4

    # Bug M4-30: film_drain on single-sample 10 W spike stays passive (E_rad <= W_film).
    pw_spike = np.zeros(n)
    pw_spike[100] = 10.0
    obs_spike = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 1, fluid_submode="viscous_lift",
        primary_material="water", mass_kg=0.1, specimen_dims_m=(0.10, 0.10, 0.001),
        power_w_48k=pw_spike,
    )
    p_film, _ = dc.film_drain(obs_spike, SR)
    e_film = 4.0 * math.pi * float(np.sum(p_film ** 2)) / (AIR_IMPEDANCE * SR)
    assert e_film <= (10.0 / SR) * 1.05  # Was 13.64x before causal passivity guard!

    # Bug M4-31 & M4-32: liquid_entry & modal_kernel & grain_response never produce NaN or duplicate 21.6 kHz collapse.
    imp = np.zeros(480)
    imp[0] = 1.0
    y_le = dc.liquid_entry(imp, 1.0e-5, 1000.0, 3162.0, SR)
    assert np.all(np.isfinite(y_le))
    bean = resolve_si_material("bean_grain")
    steel = resolve_si_material("steel")
    _, _, f_small, rt_small = dc.grain_response(bean, steel, 0.003, 0.001, SR, 0.5, 0.8)
    assert len(f_small) == 1 or len(np.unique(np.round(f_small, 3))) > 1
    _, _, f_tiny, rt_tiny = dc.grain_response(bean, steel, 0.0002, 0.0001, SR, 0.5, 0.8)
    k_tiny = dc.modal_kernel(f_tiny, rt_tiny, np.ones(len(f_tiny)), SR)
    assert np.all(np.isfinite(k_tiny)) and float(np.linalg.norm(k_tiny)) == pytest.approx(1.0)

    # Bug M4-33, M4-34, M4-35, M4-36: grain_impacts zero-speed & tau_c_s; lambda>1; causal limiter.
    g_imp = dc.grain_impacts([DiscreteStrikeEvent(0.01, 0.001, 0.0)], 4800, SR, bean, steel, 0.2, 0.002, 0.8, GLOBAL_MIC_GAIN)
    assert np.all(np.isfinite(g_imp)) and float(np.max(np.abs(g_imp))) > 0.0
    g_t1 = dc.grain_impacts([DiscreteStrikeEvent(0.01, 0.001, 0.5, tau_c_s=0.0001)], 4800, SR, bean, steel, 0.2, 0.002, 0.8, GLOBAL_MIC_GAIN)
    g_t2 = dc.grain_impacts([DiscreteStrikeEvent(0.01, 0.001, 0.5, tau_c_s=0.0200)], 4800, SR, bean, steel, 0.2, 0.002, 0.8, GLOBAL_MIC_GAIN)
    assert not np.allclose(g_t1, g_t2)

    o_r1 = CausalSceneObservation(
        "granular_flow", 0.1, n, 17, granular_submode="mineral_pour",
        primary_material="bean_grain", secondary_material="glass",
        power_w_48k=np.full(n, 0.002), grain_rate_hz_48k=np.full(n, 48000.0),
    )
    o_r2 = replace(o_r1, grain_rate_hz_48k=np.full(n, 1200000.0))
    b1, _, _ = dc.render_grains(o_r1, SR, GLOBAL_MIC_GAIN)
    b2, _, _ = dc.render_grains(o_r2, SR, GLOBAL_MIC_GAIN)
    assert not np.allclose(b1, b2)

    # Causal granular limiter: late 2 J impact must leave first 5000 samples bit-for-bit identical!
    o_g1 = CausalSceneObservation(
        "granular_flow", 0.2, 9600, 3, granular_submode="shake_pour",
        primary_material="fine_grain", secondary_material="glass",
        events=[DiscreteStrikeEvent(0.005, 0.001, 0.4, event_role="grain")],
    )
    o_g2 = replace(o_g1, events=o_g1.events + [DiscreteStrikeEvent(0.15, 2.0, 2.0, event_role="grain")])
    yg1, _ = renderer.render_mono_48k(o_g1)
    yg2, _ = renderer.render_mono_48k(o_g2)
    np.testing.assert_array_equal(yg1[:5000], yg2[:5000])


def test_m4_layer4_dry_preservation_ducking_and_shared_eligibility():
    # Bug M4-37, M4-38, M4-39: Bit-exact dry sample preservation, ducking not cancelled by RMS norm, shared eligibility.
    supp = WorldSonusFluidSupplement()
    n = 4800
    rng = np.random.default_rng(123)
    phys = np.full(n, 0.4, dtype=np.float32)
    neu = rng.standard_normal(n).astype(np.float32)
    sub_mask = np.zeros(n, dtype=bool)
    sub_mask[1000:3500] = True

    # Ineligible mechanism (elastic_bounce) returns phys untouched (matching selector=None).
    obs_inel = CausalSceneObservation(
        "elastic_bounce", 0.1, n, 1, power_w_48k=np.ones(n), submerged_mask_48k=sub_mask,
    )
    assert select_fluid_supplement_prompt(obs_inel) is None
    np.testing.assert_array_equal(supp.blend(phys, neu, obs_inel), phys)

    # Empty power_w_48k with non-empty aux_power_w_48k must NOT raise ValueError!
    obs_aux = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 1, fluid_submode="stir",
        power_w_48k=np.zeros(0), aux_power_w_48k=np.ones(n) * 0.05,
        submerged_mask_48k=sub_mask,
        events=[DiscreteStrikeEvent(0.05, 0.01, event_role="set_down")],
    )
    out = supp.blend(phys, neu, obs_aux)
    # Outside submerged_mask: BIT-EXACT identical to phys (0.4)!
    np.testing.assert_array_equal(out[:1000], phys[:1000])
    np.testing.assert_array_equal(out[3500:], phys[3500:])
    # Inside set_down protected dry window (~sample 2400): BIT-EXACT identical to phys (0.4)!
    np.testing.assert_array_equal(out[2300:2600], phys[2300:2600])

    # Adding water_slap duck must ACTUALLY attenuate texture inside the slap window (never cancelled by RMS norm!).
    n_s = 256
    obs_noduck = CausalSceneObservation(
        "fluid_basin_stir", n_s / SR, n_s, 1, fluid_submode="stir",
        power_w_48k=np.ones(n_s) * 0.05, submerged_mask_48k=np.ones(n_s, dtype=bool),
    )
    obs_duck = replace(obs_noduck, events=[DiscreteStrikeEvent(0.002, 0.01, event_role="water_slap")])
    p_s = np.full(n_s, 0.2, dtype=np.float32)
    n_s_raw = rng.standard_normal(n_s).astype(np.float32)
    o_no = supp.blend(p_s, n_s_raw, obs_noduck)
    o_dk = supp.blend(p_s, n_s_raw, obs_duck)
    assert float(np.max(np.abs(o_no - o_dk))) > 1.0e-4
