"""Stage 5 tests: Disney Principled Acoustic Knobs bijection, orthogonality, monotonicity, and 7-pillar fuzz."""
from __future__ import annotations

import math
import numpy as np
import pytest

import sensetwin.sensors.audio.pbr_engine as pbr_engine
from sensetwin.sensors.audio.pbr_engine import (
    BodyGeometrySpec,
    CausalSceneObservation,
    DiscreteStrikeEvent,
    PrincipledAcousticKnobs,
    SI_MATERIALS,
    SIMaterialPrior,
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
    panel_radiation,
)
from sensetwin.sensors.audio.pbr_engine.physics.contact import (
    hertz_duration,
    reduced_modulus,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    plate_work_fraction,
)


SR = 48000


def test_top_level_exports_and_resolve_passthrough():
    assert pbr_engine.PrincipledAcousticKnobs is PrincipledAcousticKnobs
    assert pbr_engine.SIMaterialPrior is SIMaterialPrior
    assert pbr_engine.SI_MATERIALS is SI_MATERIALS
    assert pbr_engine.resolve_si_material is resolve_si_material

    knobs = PrincipledAcousticKnobs(rigidity=0.8, density=0.6, internal_damping=0.2)
    mat = resolve_si_material(knobs)
    assert isinstance(mat, SIMaterialPrior)
    assert resolve_si_material(mat) is mat
    assert knobs.to_dict() == PrincipledAcousticKnobs.from_dict(knobs.to_dict()).to_dict()


def test_all_stock_priors_non_saturating_and_exact_bijection():
    assert len(SI_MATERIALS) == 48
    for name, prior in SI_MATERIALS.items():
        k = prior.to_knobs()
        # Continuous always-present traits must stay strictly inside (0, 1) — zero saturation!
        for field_name in (
            "rigidity",
            "density",
            "internal_damping",
            "surface_roughness",
            "contact_hardness",
            "friction",
        ):
            val = getattr(k, field_name)
            assert 0.0 < val < 1.0, f"{name}.{field_name} saturated at {val}"
        assert 0.0 <= k.porosity_fibrous <= 1.0

        # Non-zero optional traits must also lie strictly inside (0, 1); zero traits stay 0.0.
        if prior.viscosity_cst > 0.0:
            assert 0.0 < k.fluid_viscosity < 1.0
        else:
            assert k.fluid_viscosity == 0.0
        if prior.grain_radius_m > 0.0:
            assert 0.0 < k.granular_coarseness < 1.0
        else:
            assert k.granular_coarseness == 0.0
        if prior.fracture_energy_j_m2 > 0.0:
            assert 0.0 < k.fracture_toughness < 1.0
        else:
            assert k.fracture_toughness == 0.0

        # Exact SI -> knobs -> SI roundtrip to 1e-11 relative accuracy.
        rebuilt = SIMaterialPrior.from_knobs(k, name=prior.name, category=prior.category, base=prior)
        assert rebuilt.youngs_pa == pytest.approx(prior.youngs_pa, rel=1e-11)
        assert rebuilt.contact_modulus_pa == pytest.approx(prior.contact_modulus_pa, rel=1e-11)
        assert rebuilt.density_kg_m3 == pytest.approx(prior.density_kg_m3, rel=1e-11)
        assert rebuilt.loss_factor_eta == pytest.approx(prior.loss_factor_eta, rel=1e-11)
        assert rebuilt.porosity_fibrous == pytest.approx(prior.porosity_fibrous, abs=1e-12)
        assert rebuilt.surface_roughness_m == pytest.approx(prior.surface_roughness_m, rel=1e-11)
        assert rebuilt.mu_dynamic == pytest.approx(prior.mu_dynamic, rel=1e-11)
        assert rebuilt.mu_static == pytest.approx(prior.mu_static, rel=1e-11)
        assert rebuilt.viscosity_cst == pytest.approx(prior.viscosity_cst, rel=1e-11, abs=1e-12)
        assert rebuilt.grain_radius_m == pytest.approx(prior.grain_radius_m, rel=1e-11, abs=1e-12)
        assert rebuilt.fracture_energy_j_m2 == pytest.approx(prior.fracture_energy_j_m2, rel=1e-11, abs=1e-12)
        assert rebuilt.wave_speed_m_s == pytest.approx(prior.wave_speed_m_s, rel=1e-11)
        assert rebuilt.bulk_modulus_pa == pytest.approx(prior.bulk_modulus_pa, rel=1e-11)


def test_random_knobs_bijection_and_validation():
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
            "fluid_viscosity": 0.0 if rng.random() < 0.6 else float(rng.uniform(1e-4, 1.0)),
            "granular_coarseness": 0.0 if rng.random() < 0.6 else float(rng.uniform(1e-4, 1.0)),
            "fracture_toughness": 0.0 if rng.random() < 0.6 else float(rng.uniform(1e-4, 1.0)),
            "shell_hollowness": float(rng.uniform(0.0, 1.0)),
        }
        k = PrincipledAcousticKnobs(**raw)
        mat = k.to_si_material()
        k2 = mat.to_knobs(shell_hollowness=SIMaterialPrior.hollowness_for_aspect_ratio(
            SIMaterialPrior.aspect_ratio_for_hollowness(k.shell_hollowness)
        ))
        for field_name, orig in raw.items():
            assert getattr(k2, field_name) == pytest.approx(orig, abs=1e-11), field_name

    # Reject out-of-range, non-finite, and unknown fields.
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
        resolve_si_material("steel").lerp(resolve_si_material("hardwood"), 1.5)


def test_with_knobs_orthogonality():
    steel = resolve_si_material("steel")

    # 1) Tweaking rigidity changes wave_speed and youngs_pa only; density/eta/E_loc/rough/mu stay bit-exact.
    stiffer = steel.with_knobs(rigidity=0.92)
    assert stiffer.wave_speed_m_s > steel.wave_speed_m_s
    assert stiffer.density_kg_m3 == steel.density_kg_m3
    assert stiffer.loss_factor_eta == steel.loss_factor_eta
    assert stiffer.contact_modulus_pa == steel.contact_modulus_pa
    assert stiffer.surface_roughness_m == steel.surface_roughness_m
    assert stiffer.mu_dynamic == steel.mu_dynamic
    assert stiffer.mu_static == steel.mu_static

    # 2) Tweaking density preserves wave_speed_m_s (pitch orthogonal to mass/impedance!).
    lighter = steel.with_knobs(density=0.35)
    assert lighter.density_kg_m3 < steel.density_kg_m3
    assert lighter.wave_speed_m_s == pytest.approx(steel.wave_speed_m_s, rel=1e-12)
    assert lighter.loss_factor_eta == steel.loss_factor_eta
    assert lighter.contact_modulus_pa == steel.contact_modulus_pa

    # 3) Tweaking internal_damping touches ONLY loss_factor_eta.
    damped = steel.with_knobs(internal_damping=0.70)
    assert damped.loss_factor_eta > steel.loss_factor_eta
    assert damped.youngs_pa == steel.youngs_pa
    assert damped.density_kg_m3 == steel.density_kg_m3
    assert damped.contact_modulus_pa == steel.contact_modulus_pa

    # 4) Tweaking contact_hardness touches ONLY contact_modulus_pa.
    soft_skin = steel.with_knobs(contact_hardness=0.20)
    assert soft_skin.contact_modulus_pa < steel.contact_modulus_pa
    assert soft_skin.youngs_pa == steel.youngs_pa
    assert soft_skin.density_kg_m3 == steel.density_kg_m3


def test_physical_monotonicity_and_smooth_morphing():
    base = resolve_si_material("hardwood")
    dims = (0.20, 0.14, 0.020)
    spec_for = lambda m: BodyGeometrySpec(m.name, "flat_plate", m.density_kg_m3 * math.prod(dims), dims, dims[2])

    # 1) Rigidity monotonically increases fundamental plate eigenfrequency.
    f0_vals = []
    for r in (0.25, 0.45, 0.65, 0.85):
        m = base.with_knobs(rigidity=r)
        bank = compile_body_resonator(m, spec_for(m))
        f0_vals.append(float(bank.frequency_hz[0]))
    assert f0_vals == sorted(f0_vals) and f0_vals[-1] > 4.0 * f0_vals[0]

    # 2) Density at fixed rigidity monotonically increases modal mass while preserving eigenfrequency!
    mass_vals, freq_at_rho = [], []
    for d in (0.20, 0.45, 0.70, 0.90):
        m = base.with_knobs(density=d)
        bank = compile_body_resonator(m, spec_for(m))
        mass_vals.append(float(bank.mass_kg[0]))
        freq_at_rho.append(float(bank.frequency_hz[0]))
    assert mass_vals == sorted(mass_vals) and mass_vals[-1] > 10.0 * mass_vals[0]
    assert np.allclose(freq_at_rho, freq_at_rho[0], rtol=1e-6)

    # 3) Internal damping monotonically reduces RT60.
    rt_vals = []
    for eta_k in (0.15, 0.35, 0.55, 0.75):
        m = base.with_knobs(internal_damping=eta_k)
        bank = compile_body_resonator(m, spec_for(m))
        rt_vals.append(float(bank.rt60_s[0]))
    assert rt_vals == sorted(rt_vals, reverse=True) and rt_vals[0] > 10.0 * rt_vals[-1]

    # 4) Contact hardness monotonically shortens Hertz pulse duration tau_c.
    tau_vals = []
    steel = resolve_si_material("steel")
    for ch in (0.15, 0.40, 0.65, 0.90):
        m = base.with_knobs(contact_hardness=ch)
        tau_vals.append(hertz_duration(0.2, 0.02, reduced_modulus(m, steel), 1.0))
    assert tau_vals == sorted(tau_vals, reverse=True) and tau_vals[0] > 5.0 * tau_vals[-1]

    # 5) Shell hollowness monotonically lowers aspect ratio h/L and plate bending frequency.
    h_vals, f_shell = [], []
    for hol in (0.15, 0.35, 0.55, 0.75):
        ar = SIMaterialPrior.aspect_ratio_for_hollowness(hol)
        h_vals.append(ar)
        h_m = max(0.0004, 0.20 * ar)
        d_s = (0.20, 0.14, h_m)
        sp = BodyGeometrySpec(base.name, "flat_plate", base.density_kg_m3 * math.prod(d_s), d_s, h_m)
        f_shell.append(float(compile_body_resonator(base, sp).frequency_hz[0]))
    assert h_vals == sorted(h_vals, reverse=True)
    assert f_shell == sorted(f_shell, reverse=True)

    # 6) Granular coarseness monotonically enlarges grain radius and lowers grain cutoff frequency.
    gc_vals = []
    for gc in (0.20, 0.45, 0.70, 0.90):
        gm = resolve_si_material("seed_grain").with_knobs(granular_coarseness=gc)
        _, cut, _, _ = dc.grain_response(gm, base, 0.18, 0.004, SR, 0.4, 1.0)
        gc_vals.append(cut)
    assert gc_vals == sorted(gc_vals, reverse=True)

    # 7) Smooth lerp morphing across pairs (including solid -> liquid boundary hygiene!).
    for a_name, b_name in (
        ("open_cell_foam", "steel"),
        ("hardwood", "ceramic"),
        ("water_coffee", "heavy_oil"),
        ("steel", "water_coffee"),
    ):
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


def test_extreme_corners_and_random_fuzz_across_all_7_mechanisms():
    """Fuzz extreme [0, 1]^11 corners and random knob vectors across P1-P7 physics modules."""
    corners = [
        PrincipledAcousticKnobs(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        PrincipledAcousticKnobs(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
        PrincipledAcousticKnobs(1, 1, 0, 0, 1, 0, 0.2, 0, 0, 0, 0.9),   # ultra-ringing thin metal
        PrincipledAcousticKnobs(0, 0, 1, 1, 0, 1, 1.0, 0, 0, 0, 0.0),   # ultra-damped soft foam
        PrincipledAcousticKnobs(0.5, 0.5, 0.9, 0.1, 0.5, 0.0, 0.0, 1.0, 0, 0, 0),  # max viscosity liquid
        PrincipledAcousticKnobs(0.6, 0.4, 0.3, 0.6, 0.6, 0.2, 0.4, 0, 1.0, 0, 0),  # max coarse gravel
        PrincipledAcousticKnobs(0.8, 0.5, 0.1, 0.2, 0.8, 0.0, 0.3, 0, 0, 1.0, 0.7),  # max fracture shell
    ]
    rng = np.random.default_rng(777)
    for _ in range(25):
        corners.append(PrincipledAcousticKnobs(
            rigidity=float(rng.uniform(0.0, 1.0)),
            density=float(rng.uniform(0.0, 1.0)),
            internal_damping=float(rng.uniform(0.0, 1.0)),
            surface_roughness=float(rng.uniform(0.0, 1.0)),
            contact_hardness=float(rng.uniform(0.0, 1.0)),
            porosity_fibrous=float(rng.uniform(0.0, 1.0)),
            friction=float(rng.uniform(0.0, 1.0)),
            fluid_viscosity=0.0 if rng.random() < 0.5 else float(rng.uniform(0.01, 1.0)),
            granular_coarseness=0.0 if rng.random() < 0.5 else float(rng.uniform(0.01, 1.0)),
            fracture_toughness=0.0 if rng.random() < 0.5 else float(rng.uniform(0.01, 1.0)),
            shell_hollowness=float(rng.uniform(0.0, 1.0)),
        ))

    n = int(0.10 * SR)
    pw = np.full(n, 0.02, dtype=np.float64)
    vel = np.full(n, 0.15, dtype=np.float64)
    load = np.full(n, 4.0, dtype=np.float64)
    imp = np.zeros(n, dtype=np.float64)
    imp[480] = 0.5
    wall = resolve_si_material("hardwood")
    wall_spec = BodyGeometrySpec(wall.name, "flat_plate", 0.5, (0.20, 0.15, 0.015), 0.015)

    for idx, k in enumerate(corners):
        m = k.to_si_material(name=f"fuzz_{idx}")
        h_m = max(0.0005, 0.15 * SIMaterialPrior.aspect_ratio_for_hollowness(k.shell_hollowness))
        dims = (0.15, 0.12, h_m)
        mass = max(1e-3, m.density_kg_m3 * math.prod(dims))
        body = BodyGeometrySpec(m.name, "flat_plate", mass, dims, h_m)

        # P1 & P2: Modal bank, two-body impact plan, sliding plan, radiation & admittance
        bank = compile_body_resonator(m, body)
        assert np.all(np.isfinite(bank.frequency_hz)) and np.all(np.isfinite(bank.rt60_s))
        plan = compile_two_body_impact_plan(
            m, wall, body, wall_spec, [ImpactEvent(0.02, 0.6, (0.0, 0.0, 0.0), 0.01)],
        )
        assert len(plan.contacts) == 1 and math.isfinite(plan.contacts[0].law.k_hertz)
        splan = compile_two_body_slide_plan(m, wall, body, wall_spec, m.mu_dynamic)
        assert math.isfinite(splan.cutoff_hz) and math.isfinite(splan.pressure_per_sqrt_w)
        assert math.isfinite(panel_radiation(m, dims, mass, 500.0))
        assert 0.0 <= plate_work_fraction(m, h_m, 200.0) <= 1.0

        # P3: Joint panel pressure
        obs_j = CausalSceneObservation(
            "joint_lugre_and_seal", 0.10, n, seed=idx, joint_submode="hinge",
            primary_material=wall.name, secondary_material=wall.name,
            mass_kg=mass, specimen_dims_m=dims, contact_mu=m.mu_dynamic,
            slip_speed_48k=vel, load_n_48k=load, power_w_48k=pw,
        )
        yj = dc.joint_panel_pressure(obs_j, m, wall, pw, SR)
        assert yj.shape == (n,) and np.all(np.isfinite(yj))

        # P4 & P5: Compliant rubbing
        yr = dc.compliant_rubbing(obs_j, m, pw, SR, seed=idx, bank=bank, wall=wall)
        assert yr.shape == (n,) and np.all(np.isfinite(yr))

        # P6: Liquid entry (safe even for extreme viscosity & density)
        yl = dc.liquid_entry(imp, 0.0025, m.density_kg_m3, m.viscosity_cst, SR)
        assert yl.shape == (n,) and np.all(np.isfinite(yl))

        # P7: Grain response & grain impacts
        tau_g, cut_g, freq_g, rt_g = dc.grain_response(m, wall, 0.18, 0.004, SR, 0.4, 1.0)
        assert math.isfinite(tau_g) and math.isfinite(cut_g) and np.all(np.isfinite(freq_g)) and np.all(np.isfinite(rt_g))
        yg = dc.grain_impacts(
            [DiscreteStrikeEvent(0.02, 0.001, event_role="grain")],
            n, SR, m, wall, 0.18, 0.004, 1.0, 0.186,
        )
        assert yg.shape == (n,) and np.all(np.isfinite(yg))


def test_stage5_codex_final_review_fixes(tmp_path):
    """Pin every confirmed P1 & P2 defect surfaced by the final Codex xhigh adversarial diff review."""
    import hashlib
    import json
    from sensetwin.sensors.audio.pbr_engine import evidence_geometry as eg, usd_geometry as ug
    from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
        extract_scene_observation,
    )

    # 1) Stock roundtrip without explicit base/category + unified phase + validation + continuity
    glass = resolve_si_material("glass")
    steel = resolve_si_material("steel")
    aluminum = resolve_si_material("aluminum")
    cork = resolve_si_material("cork")
    hardwood = resolve_si_material("hardwood")
    water = resolve_si_material("water_coffee")
    foam = resolve_si_material("open_cell_foam")

    assert resolve_si_material(glass.to_knobs()).category == "glass"
    assert resolve_si_material(steel.to_knobs()).indentation_hardness_pa == pytest.approx(steel.indentation_hardness_pa)
    cork_rt = resolve_si_material(cork.to_knobs())
    assert (cork_rt.category, cork_rt.scrape_strip, cork_rt.eta_freq_exp) == (cork.category, cork.scrape_strip, cork.eta_freq_exp)
    assert cork_rt.mu_static == pytest.approx(cork.mu_static, rel=1e-11)

    # Cork friction edit roundtrip preserves mu_static == 0.62
    assert cork.with_knobs(friction=1.0).with_knobs(friction=cork.friction).mu_static == pytest.approx(cork.mu_static, rel=1e-11)
    # Unified phase contract across from_knobs / with_knobs / lerp
    dried_from = SIMaterialPrior.from_knobs(water.to_knobs().with_overrides(fluid_viscosity=0.0), base=water)
    dried_with = water.with_knobs(fluid_viscosity=0.0)
    assert not dried_from.is_liquid and dried_from.surface_tension_n_m == 0.0
    assert not dried_with.is_liquid and dried_with.surface_tension_n_m == 0.0
    melted = steel.with_knobs(fluid_viscosity=0.5)
    assert melted.is_liquid and melted.scrape_strip == "" and math.isinf(melted.indentation_hardness_pa) and melted.poisson == 0.5
    s49 = steel.lerp(water, 0.49)
    assert not s49.is_liquid and s49.viscosity_cst == 0.0 and s49.surface_tension_n_m == 0.0
    k_lo = steel.lerp(water, 0.499999).bulk_modulus_pa
    k_hi = steel.lerp(water, 0.5).bulk_modulus_pa
    assert k_lo == pytest.approx(k_hi, rel=1e-4)
    # Continuous indentation hardness (steel -> aluminum) & transverse wood modulus (hardwood -> steel)
    h_lo = steel.lerp(aluminum, 0.499).indentation_hardness_pa
    h_hi = steel.lerp(aluminum, 0.501).indentation_hardness_pa
    assert h_lo == pytest.approx(h_hi, rel=0.02)
    tp_lo = hardwood.lerp(steel, 0.499).contact_modulus_perp_pa
    tp_hi = hardwood.lerp(steel, 0.501).contact_modulus_perp_pa
    assert tp_lo == pytest.approx(tp_hi, rel=0.03)
    # Wood broad-face contact_hardness scales contact_modulus_perp_pa monotonically
    assert hardwood.with_knobs(contact_hardness=0.9).contact_modulus_perp_pa > 100.0 * hardwood.with_knobs(contact_hardness=0.1).contact_modulus_perp_pa
    # Tiny positive optional knob / low viscosity never exports as 0.0 absent
    assert PrincipledAcousticKnobs(fluid_viscosity=1e-18).to_si_material().fluid_viscosity > 0.0
    assert SIMaterialPrior.from_knobs(PrincipledAcousticKnobs(fluid_viscosity=0.5)).with_knobs(fluid_viscosity=1e-12).fluid_viscosity > 0.0
    # Validation: shell_hollowness rejected on with_knobs, bad lerp operand rejected, invalid SI prior rejected
    with pytest.raises(ValueError):
        steel.with_knobs(shell_hollowness=0.9)
    with pytest.raises(TypeError):
        steel.lerp("wood", 1.0)
    with pytest.raises(ValueError):
        SIMaterialPrior("bad", "metal", 1e9, 1e9, 0.8, 1000.0, 0.01, 0.0, 1e-5, "sanded_acrylic")
    with pytest.raises(ValueError):
        SIMaterialPrior("bad2", "metal", 1e9, 1e9, 0.3, 0.0, 0.01, 0.0, 1e-5, "sanded_acrylic")

    # 2) Custom SIMaterialPrior works through compile_two_body_impact_plan & porosity=1.0 porous_mat never divides by zero
    custom_steel = steel.with_knobs(density=0.5)
    foam_max = foam.with_knobs(porosity_fibrous=1.0)
    a_spec = BodyGeometrySpec(custom_steel, "solid_sphere", 0.1, (0.02, 0.02, 0.02))
    b_spec = BodyGeometrySpec(foam_max, "porous_mat", 0.2, (0.20, 0.20, 0.02), support_boundary="table_resting", is_static=True)
    plan_p = compile_two_body_impact_plan(custom_steel, foam_max, a_spec, b_spec, [ImpactEvent(0.01, 1.0, (0, 0, 0), 0.05)], resolved_geometry=True)
    assert len(plan_p.contacts) == 1 and all(math.isfinite(vr.pressure_per_n) for vr in plan_p.contacts[0].volume_radiators)

    # 3) panel_radiation respects eta_freq_exp & tiny steel receiver with empty modal bank has edge_p == 0
    rad_4k = panel_radiation(hardwood, (0.2, 0.2, 0.01), hardwood.density_kg_m3 * 0.2 * 0.2 * 0.01, 4000.0)
    assert rad_4k < 0.10  # 0.08662 with eta_freq_exp=0.15 vs 0.12567 without
    tiny_steel = BodyGeometrySpec("steel", "flat_plate", steel.density_kg_m3 * 0.01 * 0.01 * 0.002, (0.01, 0.01, 0.002), 0.002)
    splan_tiny = compile_two_body_slide_plan(steel, steel, a_spec, tiny_steel, 0.3, edge_contact=True)
    assert splan_tiny.edge_pressure_per_sqrt_w == 0.0

    # 4) USDA parser: quoted traps, >8 KiB multiline attrs, blank/corrupt fast-path numbers, exact cylinder/shear bounds
    assert len(ug.numbers(" " * 4500)) == 0
    tricky = ("1 " * 2100) + "3 e2 4 5 6"
    assert len(ug.numbers(tricky)) == 2105
    p_usd = tmp_path / "tricky.usda"
    pad = "\n".join(f"    # pad {i}" for i in range(400))
    p_usd.write_text(f'''#usda 1.0
(metersPerUnit = 1)
def Xform "Root" {{
    string note = """
    points = [(8, 8, 8)]
    float3 xformOp:scale = (9, 9, 9)
    """
    asset ref = @foo}}bar.usd@
    string single = '}}'
    def Cube "Active" (
        documentation = "active = false"
    ) {{
        {pad}
        float physics:mass =

            2.75
        double size = 1
        float3 xformOp:scale = (
            2,
            3,
            4
        )
        uniform token[] xformOpOrder = ["xformOp:scale"]
    }}
}}
''', encoding="utf-8")
    du = ug.read_asset(p_usd)
    assert du["mass_kg"] == pytest.approx(2.75)
    assert du["dims_m"] == pytest.approx((2.0, 3.0, 4.0))

    # Rotated Z cylinder keeps exact diameter 2.0 & unit-det shear keeps exact volume 2*pi
    p_cyl = tmp_path / "cyl_rot.usda"
    p_cyl.write_text('''#usda 1.0
(metersPerUnit = 1)
def Cylinder "c" {
    double radius = 1
    double height = 2
    float xformOp:rotateZ = 45
    uniform token[] xformOpOrder = ["xformOp:rotateZ"]
}
''', encoding="utf-8")
    dc_rot = ug.read_asset(p_cyl)
    assert dc_rot["dims_m"] == pytest.approx((2.0, 2.0, 2.0))
    p_shear = tmp_path / "cyl_shear.usda"
    p_shear.write_text('''#usda 1.0
(metersPerUnit = 1)
def Cylinder "c" {
    double radius = 1
    double height = 2
    matrix4d xformOp:transform = ((1, 0, 0, 0), (1, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    uniform token[] xformOpOrder = ["xformOp:transform"]
}
''', encoding="utf-8")
    assert ug.read_asset(p_shear)["primitive_volume_m3"] == pytest.approx(2.0 * math.pi)

    # 5) Wildcard child selectors in evidence_geometry
    bodies_sel = {
        "support": {
            "prim": "AudioSupport", "prim_path": "{ENV_REGEX_NS}/AudioSupport",
            "panel_materials": ("hardwood", "aluminum"),
            "bound_parts": ({"name": "LeftPlate", "material": "hardwood"}, {"name": "RightPlate", "material": "aluminum"}),
        }
    }
    _, child_m = eg._classify_body_selectors({"*/AudioSupport/*/*": {"kd": 55.0}}, "support", bodies_sel)
    assert len(child_m) == 1
    _, _, kds = eg._seam_panel_interfaces({"*/AudioSupport/Left*/*": {"kd": 123.0}}, "support", bodies_sel)
    assert kds[0] == pytest.approx(123.0)

    # 6) Granular tray_roll passivity <= 1.0 & solid Mesh block retains full thickness
    obs_mesh = CausalSceneObservation(
        "granular_flow", 0.2, int(0.2 * SR), 1, granular_submode="block_drop",
        primary_material="mineral_stone", secondary_material="steel",
        support_dims_m=(0.2, 0.2, 0.083), vessel_floor_thickness_m=0.003,
        scene_bodies={"support": {"asset": "solid_block.usda", "basis": "usda", "primitives": ("Mesh",), "dims_m": (0.2, 0.2, 0.083)}},
        power_w_48k=np.full(int(0.2 * SR), 0.01),
    )
    obs_cube = CausalSceneObservation(
        "granular_flow", 0.2, int(0.2 * SR), 1, granular_submode="block_drop",
        primary_material="mineral_stone", secondary_material="steel",
        support_dims_m=(0.2, 0.2, 0.083), vessel_floor_thickness_m=0.003,
        scene_bodies={"support": {"basis": "config", "primitives": ("Cube",), "dims_m": (0.2, 0.2, 0.083)}},
        power_w_48k=np.full(int(0.2 * SR), 0.01),
    )
    _, _, m_mesh = dc.render_grains(obs_mesh, SR, 0.186)
    _, _, m_cube = dc.render_grains(obs_cube, SR, 0.186)
    assert m_mesh["grain_cutoff_hz"] == pytest.approx(m_cube["grain_cutoff_hz"])

    # 7) Causality and energy repros across the extraction package:
    # 7a) Flat paddle adding 0.8s impact never changes pw_48k at 0.1s
    t10 = np.linspace(0.0, 1.0, 31)
    cfg_pad = tmp_path / "pad_c.json"
    cfg_pad.write_text(json.dumps({"scene": {"specimen": {"spawn": {"size": [0.06, 0.06, 0.012]}}, "support": {"spawn": {"size": [0.2, 0.2, 0.08]}}}}), encoding="utf-8")
    d_p0, d_p1 = tmp_path / "pad0.npz", tmp_path / "pad1.npz"
    ee0 = np.zeros_like(t10)
    ee1 = np.zeros_like(t10); ee1[24] = 0.01  # 0.8s
    np.savez(d_p0, times=t10, power_w=np.full_like(t10, 0.08), event_energy_j=ee0)
    np.savez(d_p1, times=t10, power_w=np.full_like(t10, 0.08), event_energy_j=ee1)
    o_p0 = extract_scene_observation({"driver": str(d_p0), "scene_channels": [["fluid", ["liquid", "receiver"]], ["impact", ["liquid", "receiver"]]], "evidence_files": {"config_json": str(cfg_pad)}}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    o_p1 = extract_scene_observation({"driver": str(d_p1), "scene_channels": [["fluid", ["liquid", "receiver"]], ["impact", ["liquid", "receiver"]]], "evidence_files": {"config_json": str(cfg_pad)}}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert o_p0.fluid_submode == "surface_slap" and o_p1.fluid_submode == "surface_slap"
    assert o_p0.power_w_48k[int(0.1 * SR)] == pytest.approx(o_p1.power_w_48k[int(0.1 * SR)])

    # 7b) Hinge stationary 1W power before restart at 1.1e-4 never bleeds MN spike onto first moving sample
    t_h = np.arange(30, dtype=np.float64) / 30.0
    pw_h = np.where(t_h < 0.2, 1.0, 1.0e-5)
    sv_h = np.where(t_h < 0.2, 0.0, 1.1e-4)
    dh, jh = tmp_path / "dh.npz", tmp_path / "jh.npz"
    np.savez(dh, times=t_h, power_w=pw_h, event_energy_j=np.zeros_like(t_h))
    np.savez(jh, signed_velocity=sv_h, metadata=json.dumps({"fps": 30.0}))
    oh = extract_scene_observation({"driver": str(dh), "joint_npz_path": str(jh), "scene_channels": [["joint", ["hinge", "door"]]]}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert float(np.max(oh.power_w_48k)) < 1.0e-4
    assert float(np.max(oh.load_n_48k)) < 50.0

    # 7c) Porcelain: no_contact=True power never feeds crack, zero work emits zero events
    src_d = tmp_path / "sources"
    src_d.mkdir(exist_ok=True)
    tr_nc = json.dumps({"samples": [{"time_s": float(ti), "state": {"fracture": 0.0 if ti < 0.6 else 1.0, "no_contact": bool(ti < 0.5)}} for ti in t10]}).encode()
    (src_d / "nc.json").write_bytes(tr_nc)
    d_nc = tmp_path / "d_nc.npz"
    np.savez(d_nc, times=t10, power_w=np.where(t10 < 0.5, 1.0, 0.0), event_energy_j=np.zeros_like(t10), physical_source_sha256=np.array(hashlib.sha256(tr_nc).hexdigest()))
    o_nc = extract_scene_observation({"driver": str(d_nc), "scene_channels": [["impact", ["ceramic", "press"]]]}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert len(o_nc.events) == 0

    # 7d) Empty events_json="{}" matches absent events_json for elastic_rubber + woven_textile_mat
    d_eb0, d_eb1 = tmp_path / "eb0.npz", tmp_path / "eb1.npz"
    np.savez(d_eb0, times=t10, power_w=np.zeros_like(t10), event_energy_j=ee1)
    np.savez(d_eb1, times=t10, power_w=np.zeros_like(t10), event_energy_j=ee1, events_json=np.array("{}"))
    o_eb0 = extract_scene_observation({"driver": str(d_eb0), "scene_channels": [["impact", ["elastic_rubber", "woven_textile_mat"]]]}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    o_eb1 = extract_scene_observation({"driver": str(d_eb1), "scene_channels": [["impact", ["elastic_rubber", "woven_textile_mat"]]]}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert o_eb0.mechanism_kind == "elastic_bounce" and o_eb1.mechanism_kind == "elastic_bounce"

