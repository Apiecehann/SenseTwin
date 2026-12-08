"""Renderer stability, causal prefixes, distributed contact and the fluid supplement."""
from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.signal import resample_poly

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


def test_high_stiffness_steel_guided_slide_stays_finite_with_a_nonzero_signal(renderer):
    # High contact stiffness must not push the guided slide into divergence.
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


def test_pure_slip_rolling_at_zero_travel_is_not_silent(renderer):
    # Slip alone must radiate when the sphere has no center travel.
    n = 4800
    obs_slip = CausalSceneObservation(
        "solid_sphere_roll_collide", 0.1, n, 7,
        primary_material="glass", secondary_material="hardwood",
        mass_kg=0.05, rolling_radius_m=0.02, contact_mu=0.25,
        load_n_48k=np.ones(n), travel_speed_48k=np.zeros(n), slip_speed_48k=np.full(n, 0.2),
    )
    y_slip, _ = renderer.render_mono_48k(obs_slip)
    assert np.all(np.isfinite(y_slip)) and float(np.max(np.abs(y_slip))) > 1.0e-5


def test_a_held_strike_does_not_alter_earlier_free_strike_samples(renderer):
    # A strike added at 70 ms must not change samples before 69 ms.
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


def test_modal_impact_radiation_energy_stays_passive():
    wood = resolve_si_material("hardwood")
    thin = BodyGeometrySpec(wood.name, "flat_plate", wood.density_kg_m3 * 0.23 * 0.18 * 0.0001, (0.23, 0.18, 0.0001), 0.0001)
    bk = compile_body_resonator(wood, thin)
    ev_thin = DiscreteStrikeEvent(0.01, 1.0e-5, tau_c_s=0.0003)
    y_thin = PBRPhysicalRenderer._render_modal_impacts(bk, [ev_thin], SR, 1.0, wood, wood)
    e_rad = 4.0 * math.pi * float(np.sum(y_thin ** 2)) / (SR * AIR_IMPEDANCE * GLOBAL_MIC_GAIN ** 2)
    # Radiation stays within 15% of the 1.0e-5 J strike energy.
    assert e_rad <= 1.0e-5 * 1.15


def test_a_zero_pickup_row_removes_the_second_event():
    wood = resolve_si_material("hardwood")
    bk1 = ModalBank(np.array([500.0]), np.array([0.05]), np.array([0.1]), np.array([1.0]),
                       np.array([[1.0], [0.0]]), ("m",), np.array([0.01]))
    y_rows = PBRPhysicalRenderer._render_modal_impacts(
        bk1, [DiscreteStrikeEvent(0.01, 1e-4), DiscreteStrikeEvent(0.05, 1e-4)], 4800, 0.1, wood, wood, include_direct=False
    )
    y_first_only = PBRPhysicalRenderer._render_modal_impacts(
        bk1, [DiscreteStrikeEvent(0.01, 1e-4)], 4800, 0.1, wood, wood, include_direct=False
    )
    np.testing.assert_allclose(y_rows, y_first_only, atol=1.0e-12)


def test_an_event_before_the_clip_window_is_rejected():
    wood = resolve_si_material("hardwood")
    bk1 = ModalBank(np.array([500.0]), np.array([0.05]), np.array([0.1]), np.array([1.0]),
                       np.array([[1.0], [0.0]]), ("m",), np.array([0.01]))
    y_pre = PBRPhysicalRenderer._render_modal_impacts(bk1, [DiscreteStrikeEvent(-0.25 / SR, 1e-3)], 480, 0.1, wood, wood)
    assert float(np.max(np.abs(y_pre))) == 0.0


def test_a_wood_drawer_stays_below_full_scale_in_float32(renderer):
    n_d = 4800
    obs_dr = CausalSceneObservation(
        "joint_lugre_and_seal", 0.1, n_d, 11, joint_submode="wood_drawer",
        primary_material="hardwood", secondary_material="hardwood",
        specimen_dims_m=(0.3, 0.25, 0.1), mass_kg=1.0, contact_mu=0.35,
        load_n_48k=np.full(n_d, 100.0), slip_speed_48k=np.full(n_d, 0.12),
    )
    y_dr, _ = renderer.render_mono_48k(obs_dr)
    # Full scale is 1.0; the drawer keeps its peak below 0.96 in float32.
    assert y_dr.dtype == np.float32 and float(np.max(np.abs(y_dr))) < 0.96


def test_sphere_against_open_vessel_uses_the_declared_geometry():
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


def test_lugre_rejects_mismatched_input_arrays(renderer):
    with pytest.raises(ValueError):
        renderer._call_lugre_c([500.0, 900.0], [0.05], [0.1], [1.0], "steel", np.zeros(10), np.zeros(10), 1, 0.2)
    with pytest.raises(ValueError):
        renderer._call_lugre_c([500.0], [0.05], [0.1], [1.0], "steel", np.zeros(10), np.zeros(8), 1, 0.2)


def test_lugre_with_zero_friction_returns_silence(renderer):
    z_out = renderer._call_lugre_c([800.0], [0.02], [0.01], [1.0], "steel", np.full(480, 0.1), np.ones(480), 1, 0.0)
    assert float(np.max(np.abs(z_out))) == 0.0


def test_an_empty_cantilever_bank_still_emits_a_release_front(renderer):
    obs_cant = CausalSceneObservation(
        "joint_lugre_and_seal", 0.1, 4800, 1, joint_submode="cantilever_pluck",
        primary_material="steel", secondary_material="hardwood",
        beam_dims_m=(0.01, 0.008, 0.007), mass_kg=0.004,
        events=[DiscreteStrikeEvent(0.01, 0.01)],
    )
    y_cant, meta_c = renderer.render_mono_48k(obs_cant)
    assert meta_c["modes_hz"] == []
    assert float(np.max(np.abs(y_cant))) > 1.0e-4


def test_a_narrowband_filter_stays_unit_energy():
    # A 1 Hz band around 1 kHz must stay at unit energy (0 dB).
    imp = np.zeros(8 * SR)
    imp[0] = 1.0
    h_nb = dc.band_filter(imp, (1000.0, 1001.0), SR)
    gain_db = 20.0 * math.log10(float(np.linalg.norm(h_nb)))
    assert abs(gain_db) < 0.2


def test_driven_modes_integrate_to_zero_dc_bias():
    bk_dc = ModalBank(np.array([100.0]), np.array([0.01]), np.array([0.1]), np.array([1.0]),
                         np.array([[1.0]]), ("m",), np.array([0.05]))
    imp_s = np.zeros(4800)
    imp_s[0] = 1.0
    y_dm = dc.driven_modes(imp_s, bk_dc, SR)
    assert abs(float(np.sum(y_dm)) / SR) < 1.0e-4


def test_cardboard_tear_differs_from_paper(renderer):
    n = 4800
    obs_pap = CausalSceneObservation(
        "soft_deform_fracture", 0.1, n, 7, soft_submode="paper_tear",
        primary_material="paper", power_w_48k=np.full(n, 0.008),
    )
    obs_crd = replace(obs_pap, primary_material="cardboard")
    y_pap, _ = renderer.render_mono_48k(obs_pap)
    y_crd, _ = renderer.render_mono_48k(obs_crd)
    assert not np.allclose(y_pap, y_crd)


def test_open_cell_foam_at_low_power_is_not_silenced(renderer):
    # Zero slip speed must not gate the foam's 0.02 W dissipation.
    n = 4800
    obs_foam = CausalSceneObservation(
        "soft_deform_fracture", 0.1, n, 3, soft_submode="open_cell_foam",
        primary_material="open_cell_foam", secondary_material="hardwood",
        power_w_48k=np.full(n, 0.02), slip_speed_48k=np.zeros(n),
    )
    y_foam, _ = renderer.render_mono_48k(obs_foam)
    assert float(np.max(np.abs(y_foam))) > 1.0e-3


def test_splitting_a_strike_into_two_coincident_events_preserves_energy(renderer):
    # Two half-energy coincident strikes must match one full strike.
    n = 4800
    o1 = CausalSceneObservation(
        "soft_deform_fracture", 0.1, n, 5, soft_submode="adhesive_peel",
        events=[DiscreteStrikeEvent(0.02, 1.0e-5)],
    )
    o2 = replace(o1, events=[DiscreteStrikeEvent(0.02, 5.0e-6), DiscreteStrikeEvent(0.02, 5.0e-6)])
    y1, _ = renderer.render_mono_48k(o1)
    y2, _ = renderer.render_mono_48k(o2)
    np.testing.assert_allclose(y1, y2, rtol=1.0e-5, atol=1.0e-7)


def test_unsorted_droplets_are_ordered_before_the_native_call(renderer):
    # Droplets arrive out of order; the native call must see them sorted.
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
    # 600 samples is 12.5 ms; the sorted train starts with the 10 ms drop.
    assert first_nz < 600


def test_a_mismatched_fluid_buffer_length_is_rejected():
    n = 4800
    fluid_renderer = object.__new__(PBRPhysicalRenderer)
    with pytest.raises(ValueError):
        fluid_renderer._call_fluid_c(
            np.zeros(n), np.zeros(100), np.zeros(0), np.zeros(0), np.zeros(0),
            0.001, 0.004, 1.8, 0.14, 1.05, 1.0, 1.0, 0.12, 0.04, 3.2, 0.0, [], 1, n_samples=n,
        )


def test_the_native_fluid_library_starts_the_sorted_train_early(renderer):
    from pathlib import Path
    n = 4800
    obs_fl = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 9, fluid_submode="object_drop",
        primary_material="water", secondary_material="ceramic",
        droplet_events=[(0.075, 0.003, 0.2), (0.010, 0.002, 0.1)],
    )
    root = Path(__file__).resolve().parents[1]
    for cand in (root / "build" / "libsdt_pbr_fluid.so", root / ".pytest_cache" / "native66" / "pbr.dll"):
        if cand.exists():
            real_r = PBRPhysicalRenderer(renderer.lib, cand)
            y_real, _ = real_r.render_mono_48k(obs_fl)
            nz_real = int(np.flatnonzero(np.abs(y_real) > 1.0e-6)[0])
            # 600 samples is 12.5 ms; the sorted train starts with the 10 ms drop.
            assert nz_real < 600
            break


def test_viscous_lift_mixes_discrete_water_slaps_without_continuous_power(renderer):
    n = 4800
    obs_vl = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 9, fluid_submode="viscous_lift",
        primary_material="water", secondary_material="ceramic",
        events=[DiscreteStrikeEvent(0.02, 0.005, event_role="water_slap")],
    )
    y_vl, _ = renderer.render_mono_48k(obs_vl)
    assert float(np.max(np.abs(y_vl))) > 1.0e-4


def test_a_single_sample_power_spike_stays_passive():
    n = 4800
    pw_spike = np.zeros(n)
    pw_spike[100] = 10.0
    obs_spike = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 1, fluid_submode="viscous_lift",
        primary_material="water", mass_kg=0.1, specimen_dims_m=(0.10, 0.10, 0.001),
        power_w_48k=pw_spike,
    )
    p_film, _ = dc.film_drain(obs_spike, SR)
    e_film = 4.0 * math.pi * float(np.sum(p_film ** 2)) / (AIR_IMPEDANCE * SR)
    # Radiation stays within 5% of the single-sample 10 W film work.
    assert e_film <= (10.0 / SR) * 1.05


def test_liquid_entry_impulse_stays_finite():
    imp = np.zeros(480)
    imp[0] = 1.0
    y_le = dc.liquid_entry(imp, 1.0e-5, 1000.0, 3162.0, SR)
    assert np.all(np.isfinite(y_le))


def test_small_grain_modes_do_not_collapse_to_one_frequency():
    bean = resolve_si_material("bean_grain")
    steel = resolve_si_material("steel")
    _, _, f_small, rt_small = dc.grain_response(bean, steel, 0.003, 0.001, SR, 0.5, 0.8)
    assert len(f_small) == 1 or len(np.unique(np.round(f_small, 3))) > 1


def test_a_tiny_grain_modal_kernel_stays_normalized():
    bean = resolve_si_material("bean_grain")
    steel = resolve_si_material("steel")
    _, _, f_tiny, rt_tiny = dc.grain_response(bean, steel, 0.0002, 0.0001, SR, 0.5, 0.8)
    k_tiny = dc.modal_kernel(f_tiny, rt_tiny, np.ones(len(f_tiny)), SR)
    assert np.all(np.isfinite(k_tiny)) and float(np.linalg.norm(k_tiny)) == pytest.approx(1.0)


def test_a_zero_speed_grain_impact_still_produces_sound():
    bean = resolve_si_material("bean_grain")
    steel = resolve_si_material("steel")
    g_imp = dc.grain_impacts([DiscreteStrikeEvent(0.01, 0.001, 0.0)], 4800, SR, bean, steel, 0.2, 0.002, 0.8, GLOBAL_MIC_GAIN)
    assert np.all(np.isfinite(g_imp)) and float(np.max(np.abs(g_imp))) > 0.0


def test_grain_impact_duration_changes_the_waveform():
    bean = resolve_si_material("bean_grain")
    steel = resolve_si_material("steel")
    g_t1 = dc.grain_impacts([DiscreteStrikeEvent(0.01, 0.001, 0.5, tau_c_s=0.0001)], 4800, SR, bean, steel, 0.2, 0.002, 0.8, GLOBAL_MIC_GAIN)
    g_t2 = dc.grain_impacts([DiscreteStrikeEvent(0.01, 0.001, 0.5, tau_c_s=0.0200)], 4800, SR, bean, steel, 0.2, 0.002, 0.8, GLOBAL_MIC_GAIN)
    assert not np.allclose(g_t1, g_t2)


def test_a_grain_rate_above_nyquist_changes_the_grain_bed():
    n = 4800
    o_r1 = CausalSceneObservation(
        "granular_flow", 0.1, n, 17, granular_submode="mineral_pour",
        primary_material="bean_grain", secondary_material="glass",
        power_w_48k=np.full(n, 0.002), grain_rate_hz_48k=np.full(n, 48000.0),
    )
    o_r2 = replace(o_r1, grain_rate_hz_48k=np.full(n, 1200000.0))
    b1, _, _ = dc.render_grains(o_r1, SR, GLOBAL_MIC_GAIN)
    b2, _, _ = dc.render_grains(o_r2, SR, GLOBAL_MIC_GAIN)
    assert not np.allclose(b1, b2)


def test_a_late_grain_impact_leaves_earlier_samples_unchanged(renderer):
    # A 2 J impact at 150 ms cannot alter the first 5000 samples.
    o_g1 = CausalSceneObservation(
        "granular_flow", 0.2, 9600, 3, granular_submode="shake_pour",
        primary_material="fine_grain", secondary_material="glass",
        events=[DiscreteStrikeEvent(0.005, 0.001, 0.4, event_role="grain")],
    )
    o_g2 = replace(o_g1, events=o_g1.events + [DiscreteStrikeEvent(0.15, 2.0, 2.0, event_role="grain")])
    yg1, _ = renderer.render_mono_48k(o_g1)
    yg2, _ = renderer.render_mono_48k(o_g2)
    np.testing.assert_array_equal(yg1[:5000], yg2[:5000])


def test_an_ineligible_mechanism_leaves_the_dry_signal_untouched():
    supp = WorldSonusFluidSupplement()
    n = 4800
    rng = np.random.default_rng(123)
    phys = np.full(n, 0.4, dtype=np.float32)
    neu = rng.standard_normal(n).astype(np.float32)
    sub_mask = np.zeros(n, dtype=bool)
    sub_mask[1000:3500] = True
    obs_inel = CausalSceneObservation(
        "elastic_bounce", 0.1, n, 1, power_w_48k=np.ones(n), submerged_mask_48k=sub_mask,
    )
    assert select_fluid_supplement_prompt(obs_inel) is None
    np.testing.assert_array_equal(supp.blend(phys, neu, obs_inel), phys)


def test_empty_power_with_auxiliary_power_preserves_dry_samples():
    supp = WorldSonusFluidSupplement()
    n = 4800
    rng = np.random.default_rng(123)
    phys = np.full(n, 0.4, dtype=np.float32)
    neu = rng.standard_normal(n).astype(np.float32)
    sub_mask = np.zeros(n, dtype=bool)
    sub_mask[1000:3500] = True
    obs_aux = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 1, fluid_submode="stir",
        power_w_48k=np.zeros(0), aux_power_w_48k=np.ones(n) * 0.05,
        submerged_mask_48k=sub_mask,
        events=[DiscreteStrikeEvent(0.05, 0.01, event_role="set_down")],
    )
    out = supp.blend(phys, neu, obs_aux)
    # Outside the submerged mask the dry signal stays bit-exact.
    np.testing.assert_array_equal(out[:1000], phys[:1000])
    np.testing.assert_array_equal(out[3500:], phys[3500:])
    # A set-down at 50 ms protects a dry window around sample 2400.
    np.testing.assert_array_equal(out[2300:2600], phys[2300:2600])


def test_a_water_slap_duck_attenuates_the_submerged_texture():
    supp = WorldSonusFluidSupplement()
    n_s = 256
    rng = np.random.default_rng(123)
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


def _seam_observation(mu_pair):
    """A slide across a two-panel seam, with one friction coefficient per panel."""
    n = 4800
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


def test_each_seam_panel_uses_its_own_friction(renderer):
    n = 4800
    y_35_0, _ = renderer.render_mono_48k(_seam_observation((0.35, 0.0)))
    y_0_35, _ = renderer.render_mono_48k(_seam_observation((0.0, 0.35)))
    # 25 ms after the seam the first panel's resonant tail has decayed: a frictionless second panel stays silent.
    assert float(np.sqrt(np.mean(y_35_0[n // 2 + 1200 :] ** 2))) < 1.0e-6
    assert float(np.sqrt(np.mean(y_0_35[n // 2 + 1200 :] ** 2))) > 1.0e-3


def test_a_pure_slip_rolling_contact_is_not_silenced_by_its_power_channel(renderer):
    n = 4800
    obs_ps = CausalSceneObservation(
        "solid_sphere_roll_collide", 0.1, n, 7,
        primary_material="glass", secondary_material="hardwood",
        mass_kg=0.05, rolling_radius_m=0.02, contact_mu=0.25,
        load_n_48k=np.ones(n), travel_speed_48k=np.zeros(n),
        slip_speed_48k=np.full(n, 0.2), power_w_48k=np.full(n, 0.05),
    )
    y_ps, _ = renderer.render_mono_48k(obs_ps)
    assert float(np.max(np.abs(y_ps))) > 1.0e-4


def test_a_hot_glass_grain_packet_stays_below_the_clip_point(renderer):
    obs_hot = CausalSceneObservation(
        "granular_flow", 0.15, 7200, 5, granular_submode="shake_pour",
        primary_material="glass", secondary_material="hardwood",
        support_dims_m=(0.12, 0.108, 0.001),
        events=[DiscreteStrikeEvent(0.02, 0.2, 2.0, event_role="grain")],
    )
    y_hot, _ = renderer.render_mono_48k(obs_hot)
    assert max(float(np.max(np.abs(y_hot))), float(np.max(np.abs(resample_poly(y_hot, 1, 2))))) < 0.85


def test_future_withdrawal_work_does_not_change_earlier_film_drain():
    pw1 = np.zeros(1000); pw1[:30] = 0.22
    pw2 = pw1.copy(); pw2[500:] = 0.044
    o_f1 = CausalSceneObservation("fluid_basin_stir", 1000 / SR, 1000, 1, fluid_submode="viscous_lift",
                                  primary_material="water", mass_kg=0.01, specimen_dims_m=(0.30, 0.30, 0.002), power_w_48k=pw1)
    o_f2 = replace(o_f1, power_w_48k=pw2)
    f1, _ = dc.film_drain(o_f1, SR)
    f2, _ = dc.film_drain(o_f2, SR)
    np.testing.assert_array_equal(f1[:450], f2[:450])


def test_the_grain_rng_prefix_is_invariant_to_suffix_occupancy():
    rate1 = np.full(480, 1.0e11)
    rate2 = rate1.copy(); rate2[240:] = 48000.0
    o_hi1 = CausalSceneObservation("granular_flow", 0.01, 480, 3, granular_submode="mineral_pour",
                                   primary_material="bean_grain", secondary_material="glass",
                                   power_w_48k=np.full(480, 0.01), grain_rate_hz_48k=rate1)
    o_hi2 = replace(o_hi1, grain_rate_hz_48k=rate2)
    b_hi1, _, _ = dc.render_grains(o_hi1, SR, GLOBAL_MIC_GAIN)
    b_hi2, _, _ = dc.render_grains(o_hi2, SR, GLOBAL_MIC_GAIN)
    np.testing.assert_array_equal(b_hi1[:240], b_hi2[:240])


def test_a_protected_dry_window_keeps_the_physical_signal_in_float64():
    supp = WorldSonusFluidSupplement()
    n = 4800
    phys64 = np.zeros(n, dtype=np.float64)
    phys64[2400:2500] = 0.5  # inside the set_down protected dry window
    obs_l4 = CausalSceneObservation(
        "fluid_basin_stir", 0.1, n, 1, fluid_submode="stir",
        power_w_48k=np.full(n, 0.05), submerged_mask_48k=np.ones(n, dtype=bool),
        events=[DiscreteStrikeEvent(2450 / SR, 0.01, event_role="set_down")],
    )
    out64 = supp.blend(phys64, np.random.default_rng(1).standard_normal(n), obs_l4)
    assert out64.dtype == np.float64
    np.testing.assert_array_equal(out64, phys64)
