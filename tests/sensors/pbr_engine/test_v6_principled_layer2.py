"""SI gates using the production plans, translation, friction and radiation.

Only the unbuilt native symbol is substituted, by a reference contact integrator
and closed-form modal impulse responses. Fixtures specify normal work explicitly.
"""
from __future__ import annotations

import ast
from dataclasses import replace
import inspect
import json
import math
from pathlib import Path
import re
import tempfile
import textwrap
import zlib

import numpy as np
import pytest
from scipy.signal import firwin, lfilter, resample_poly, upfirdn

from sensetwin.sensors.audio.pbr_engine import layer2_principled as model
from sensetwin.sensors.audio.pbr_engine.layer1_extractor import CausalSceneObservation, DiscreteStrikeEvent, extract_scene_observation, SR
from sensetwin.sensors.audio.pbr_engine.layer3_renderer import PBRPhysicalRenderer, GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.presets import MATERIAL_PRESETS, PBRAcousticLibrary
from sensetwin.sensors.audio.pbr_engine.si_materials import SI_MATERIALS, resolve_si_material as material

ROOT = Path(__file__).resolve().parents[3]
ENGINE_DIR = ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine"
MECHANISMS = {
    "cup": ("open_vessel_chime", "aluminum", "steel"),
    "box": ("hollow_box_lid_tap", "thin_wood_shell", "vulcanized_rubber"),
    "wood": ("solid_block_slide_impact", "hardwood", "hardwood"),
    "nest": ("hollow_vessel_nesting", "stainless_steel", "stainless_steel"),
    "mat": ("elastic_bounce", "elastic_rubber", "woven_textile_mat"),
    "roll": ("solid_sphere_roll_collide", "phenolic_sphere", "hardwood"),
    "guide": ("planar_guided_slide", "hardwood", "wood_medium"),
}


def observation(body, points=None, **kwargs):
    kind, first, second = MECHANISMS[body]
    if points is None:
        points = [(0., 0., 0.)]
    v = kwargs.pop("velocity", 1.)
    work = kwargs.pop("energy", .014)
    events = [DiscreteStrikeEvent(.005+idx*.12, work, v, .0003, math.hypot(x, y), z, x, y)
              for idx, (x, y, z) in enumerate(points)]
    defaults = dict(mass_kg=.14 if body == "cup" else .10, vessel_height_m=.155,
                    contact_kd=320. if body == "cup" else None, support_length_m=1.,
                    slide_surface_material="hardwood")
    defaults.update(kwargs)
    return CausalSceneObservation(kind, .45, int(.45*SR), 1234, primary_material=first,
                                 secondary_material=second, events=events, **defaults)


def compile_obs(obs):
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    ev = [model.ImpactEvent(e.time_s, e.v_impact_m_s, (e.rel_dx_m, e.rel_dy_m, e.rel_dz_m),
                            e.energy_j) for e in obs.events]
    return model.compile_two_body_impact_plan(material(a.material), material(b.material),
                                              a, b, ev, table, obs.contact_kd)


def canary_observations():
    """Local reconstructions. The supervisor supplied work and sampled speed for
    the arm, sampled and recorded work for the strong block, bowl dimensions,
    and maximum sliding power. Unreported trajectories are synthetic.
    """
    cup = observation("cup", [(.036, 0., .145), (0., 0., 0.)],
                      energy=.003525, velocity=.0454, target_mass_kg=.21)
    cup = replace(cup, duration_s=8., n_samples=8*SR,
                  events=[replace(e, time_s=s) for e, s in zip(cup.events, (1.204, 4.821))])
    def box(dx):
        return observation("box", [(dx, 0., 0.)], energy=.003366, velocity=.045, mass_kg=.07)

    # Equal-volume hardwood stock gives ~0.315 ms for the stronger sampled
    # strike. Infer the lighter speed from tau proportional to v^(-1/5).
    mass = .17
    span = (mass/material("hardwood").density_kg_m3)**(1/3)
    dims = (2*span, span, span/2)
    def stack(work, speed):
        return observation("wood", mass_kg=mass, target_mass_kg=mass, specimen_dims_m=dims,
                           support_dims_m=dims, energy=work, velocity=speed)

    speed_b = math.sqrt(2*.042/(mass/2))
    speed_a = speed_b*(.315/.391)**5
    # Stock dimensions inferred from the archived receiver modes and the
    # reported 0.312 ms contact. The continuous drive is a reconstruction of
    # the approach, coast and release, shared by both outcomes.
    wood = observation("wood", mass_kg=.095, target_mass_kg=.065, char_length_m=(.095/650)**(1/3),
                       target_char_length_m=(.065/650)**(1/3), energy=.001389, velocity=.20, contact_kd=120.)
    wood = replace(wood, duration_s=1.5, n_samples=int(1.5*SR))
    times = np.arange(wood.n_samples)/SR
    sliding = np.interp(times, [.80, .90, 1., 1.15, 1.35], [0., 1., 1., .14, 0.])
    miss = replace(wood, events=[], power_w_48k=.07*sliding, slip_speed_48k=.18*sliding)
    hit = replace(miss, events=[replace(wood.events[0], time_s=1.096)])
    return {
        "cup": cup, "box_center": box(0.), "box_edge": box(.42*.18),
        "wood_light": stack(.5*(mass/2)*speed_a**2, speed_a), "wood_strong": stack(.097, speed_b),
        "nest": observation("nest", mass_kg=.18, target_mass_kg=.432, support_dims_m=(.22, .22, .049),
                            slide_surface_material="stainless_steel", energy=.014, velocity=.30),
        "slide_hit": hit, "slide_miss": miss,
        "mat": observation("mat", support_dims_m=(.35, .28, .0125)),
    }


def hc_reference(v0, mass, k, hc, rate):
    # Drift-kick symplectic Euler, unilateral HC force in N. Also record the
    # elastic + kinetic energy throughout compression (a finite rebound alone
    # would not catch a transient integration explosion).
    x, v = 0., v0
    tau = 2.87*(mass**2/(.5625*k*k*v0))**.2
    sub = max(1, math.ceil(160/(rate*tau)))
    dt = 1/(rate*sub)
    peak_energy = .5*mass*v*v
    trace = []
    max_steps = math.ceil(max(8.0, 2.5 + 1.2 * (max(0.0, hc * v0) ** 0.65)) * tau * rate) + 128
    for _ in range(max_steps):
        mean_force = 0.
        for _ in range(sub):
            x += dt*v
            if x <= 0:
                trace.append(mean_force/sub)
                return np.array(trace), v, peak_energy
            f = k*x**1.5*max(0., 1+hc*v)
            v -= dt*f/mass
            peak_energy = max(peak_energy, .5*mass*v*v + .4*k*x**2.5)
            mean_force += f
        trace.append(mean_force/sub)
    raise AssertionError("Unreleased contact")


class ReferenceSymbol:
    """Same C ABI, independently decimated with scipy and propagated by damped poles."""

    def sdt_pbr_render_principled_impacts(self, modes_a, na, pickup_a, modes_b, nb, pickup_b,
                                          events, ne, seating, sr, audio, force, df, pulses,
                                          derivatives, stride, n):
        assert events.shape == (ne, 6) and pulses.shape == derivatives.shape == (ne, stride)
        starts = np.floor(events[:, 0]*sr).astype(int)
        for e, (time, v, mass, k, hc, tau) in enumerate(events):
            os = 16 if tau < 8.e-5 else 8
            fine, _, _ = hc_reference(v, mass, k, hc, sr*os)
            phase = math.floor((time*sr-starts[e])*os+.5)
            fine = np.pad(fine, (phase, 1))
            fir = firwin(96*os+1, .89/os, window="blackman")
            for signal, total, dest in ((fine, force, pulses),
                                        (np.diff(fine, prepend=0)*sr*os, df, derivatives)):
                dec = upfirdn(fir, signal, down=os)
                dest[e, :len(dec)] = dec
                count = min(n-starts[e], len(dec))
                total[starts[e]:starts[e]+count] += dec[:count]
        envelope = np.cumprod(seating)
        for modes, count, pickup in ((modes_a, na, pickup_a), (modes_b, nb, pickup_b)):
            assert modes.shape == (count, 4) and pickup.shape == (ne, count)
            for j, (hz, rt, mass, gain) in enumerate(modes):
                drive = np.zeros(n)
                for e, start in enumerate(starts):
                    length = min(n-start, stride)
                    drive[start:start+length] += pulses[e, :length]*pickup[e, j]/(sr*mass)
                gamma = np.log(1000.)/rt
                pole = np.exp((-gamma+2j*np.pi*hz)/sr)
                state = lfilter([1.], [1., -pole], drive/envelope)*envelope
                audio += gain*(state.real-gamma/(2*np.pi*hz)*state.imag)
        return 0


@pytest.fixture
def renderer():
    obj = PBRPhysicalRenderer.__new__(PBRPhysicalRenderer)
    obj.sdt_so = ReferenceSymbol()
    # Synthetic *spatial* strip samples exercise the production measured-strip
    # interpolation without requiring the externally distributed Clatter assets.
    lib = PBRAcousticLibrary.__new__(PBRAcousticLibrary)
    lib._strip_cache = {m.scrape_strip: (np.sin(np.arange(1024)*.7), .00001394068, 1.)
                        for m in SI_MATERIALS.values() if m.scrape_strip}
    lib._strip_grain_cache = {m.scrape_strip: (np.sin(np.arange(128)*.7), .0035)
                             for m in SI_MATERIALS.values() if m.scrape_strip}
    obj.lib = lib
    return obj


def spectral(signal):
    return np.fft.rfftfreq(len(signal), 1/SR), abs(np.fft.rfft(signal))**2


def centroid(signal):
    f, p = spectral(signal)
    return np.average(f, weights=p)


def high_fraction(signal, hz):
    f, p = spectral(signal)
    return p[f > hz].sum()/p.sum()


def test_no_scene_ids_or_variant_letter_decisions():
    for path in (ENGINE_DIR).glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"\bP[1-7][_/][0-9]{2}\b", source), path
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert, ast.comprehension)):
                tests = node.ifs if isinstance(node, ast.comprehension) else [node.test]
                for test in tests:
                    assert not any(isinstance(k, ast.Constant) and isinstance(k.value, str)
                                   and re.fullmatch("[A-D]", k.value) for k in ast.walk(test)), path
            if isinstance(node, ast.MatchValue) and isinstance(node.value, ast.Constant):
                assert node.value.value not in ("A", "B", "C", "D"), path


def test_unified_dispatch_calibration_and_native_contract():
    cls = PBRPhysicalRenderer
    tree = ast.parse(textwrap.dedent(inspect.getsource(cls.render_mono_48k)))
    dispatch = next(d for d in ast.walk(tree) if isinstance(d, ast.Dict)
                    and any(getattr(key, "value", "") == "elastic_bounce" for key in d.keys))
    routes = {key.value: val.attr for key, val in zip(dispatch.keys, dispatch.values)}
    assert {routes[x[0]] for x in MECHANISMS.values()} == {"_render_principled_rigid_contact"}
    from sensetwin.sensors.audio.pbr_engine.layer3 import (
        rigid_contact, rigid_contact_tail)
    stages = (
        cls._render_principled_rigid_contact,
        rigid_contact._stage_contact_inputs,
        rigid_contact._stage_impact_plan,
        rigid_contact_tail._stage_slide_fields,
        rigid_contact_tail._stage_slide_render,
        rigid_contact_tail._stage_contact_finalize,
    )
    src = "\n".join(inspect.getsource(part) for part in stages)
    assert src.count("GLOBAL_MIC_GAIN") == 1 and "mic_gain=" not in src and "tanh" not in src
    for filename in ("si_materials.py", "layer2_principled.py"):
        src = (ENGINE_DIR/filename).read_text(encoding="utf-8")
        assert not any(kind in src for kind, _, _ in MECHANISMS.values())
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 3:
                assert not all(isinstance(v, ast.Constant) and isinstance(v.value, (float, int))
                               and v.value >= 30 for v in node.elts), "literal Hz bank"
    cpp = (ENGINE_DIR/"native/sdt_fluid_stream.cpp").read_text(encoding="utf-8")
    parameters = re.search(r'extern "C" int sdt_pbr_render_principled_impacts\((.*?)\)', cpp, re.S)[1]
    assert [p.split()[-1].lstrip("*") for p in parameters.split(",")] == [
        "modes_a", "n_modes_a", "ev_pickup_a", "modes_b", "n_modes_b", "ev_pickup_b",
        "events", "n_events", "seating_decay", "sample_rate", "out_audio", "out_force",
        "out_dforce_dt", "event_force", "event_dforce_dt", "pulse_stride", "n_samples"]
    assert 'extern "C" int sdt_pbr_render_coupled_impacts(' in cpp


def test_materials_and_exact_si_outside_knob_range():
    for key in MATERIAL_PRESETS:
        assert material(key) in SI_MATERIALS.values()
    assert material("aluminium") is material("aluminum")
    assert material("wood-hard-1") is material("hardwood")
    assert material("damped_mat") is material("woven_textile_mat")
    assert material("elastic_rubber") != material("vulcanized_rubber")
    assert material("open_cell_foam").contact_modulus_pa == 90000
    for mat in SI_MATERIALS.values():
        for knob in ("rigidity", "density", "internal_damping", "surface_roughness", "contact_hardness",
                     "shell_hollowness", "porosity_fibrous", "fluid_viscosity", "granular_coarseness"):
            assert 0 <= getattr(mat, knob) <= 1


def test_extraction_preserves_materials_and_points():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp)/"driver.npz"
        events = [{"time_s": .02, "energy_j": .01, "v_impact_m_s": .8}]
        np.savez(path, times=[0., .02], events_json=json.dumps({"events": events}))
        pos = np.zeros((2, 2, 7))
        pos[1, 1, :3] = [.05, -.04, .02]
        states = Path(tmp)/"states.npz"
        np.savez(states, poses_xyzw=pos, fps=50.)
        row = dict(driver=str(path), evidence_files={"states_npz": str(states)})
        for kind, m1, m2 in (MECHANISMS["box"], MECHANISMS["mat"]):
            obs = extract_scene_observation(dict(row, scene_channels=[["impact", [m1, m2]]]),
                                            {"canonical": tmp, "contacts": tmp}, .1)
            assert (obs.mechanism_kind, obs.primary_material, obs.secondary_material) == (kind, m1, m2)
            ev = obs.events[0]
            np.testing.assert_allclose([ev.rel_dx_m, ev.rel_dy_m, ev.rel_r_xy_m, ev.rel_dz_m],
                                       [.05, -.04, math.hypot(.05, .04), .02])
        spec = Path(tmp)/"materials.json"
        spec.write_text(json.dumps({"table": {"material": "wood_hard_1"}}), encoding="utf-8")
        row["evidence_files"]["spec_json"] = str(spec)
        obs = extract_scene_observation(dict(row, scene_channels=[["slide", ["stainless_steel", "stainless_steel"]]]),
                                        {"canonical": tmp, "contacts": tmp}, .1)
        assert (obs.slide_surface_material, obs.table_material) == ("stainless_steel", "hardwood")
        protocol = Path(tmp)/"contact.json"
        protocol.write_text(json.dumps({"protocol": {"contact_meter": "cup rim",
            "contact_materials": {"Support": {"kd": 320}, "SupportMount": {"kd": 640}}}}), encoding="utf-8")
        row["evidence_files"]["variant_json"] = str(protocol)
        obs = extract_scene_observation(dict(row, scene_channels=[["impact", ["aluminum", "steel"]]]),
                                        {"canonical": tmp, "contacts": tmp}, .1)
        assert (obs.contact_kd, obs.mount_damping_ns_m) == (320, 640)


def test_two_body_hertz_separation_and_series_units():
    limits = {"nest": (80e9, 120e9, .001, .08), "wood": (3.5e9, 10e9, .08, .25),
              "box": (6e6, 20e6, 1., 2.8), "mat": (.15e6, 1e6, 2.8, 7.5)}
    for case, (elo, ehi, tlo, thi) in limits.items():
        obs = observation(case, [(0., 0., 0.), (.42*.18, 0., 0.)])
        a, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
        for c in compile_obs(obs).contacts:
            law = c.law
            assert elo < law.e_star_pa < ehi and tlo < law.tau_c_s*1000 < thi
            bare = model.compute_two_body_contact_law(material(a.material), material(b.material),
                                                     a, b, c.velocity_m_s, c.mass_eff_kg)
            radius = 1/(1/a.curvature_m+1/b.curvature_m)
            expected_k = 4/3*bare.e_star_pa*math.sqrt(radius)
            assert bare.k_hertz == pytest.approx(expected_k)
            assert bare.tau_c_s == pytest.approx(2.87*(c.mass_eff_kg**2/(radius*bare.e_star_pa**2*c.velocity_m_s))**.2)
            assert law.k_hertz <= bare.k_hertz and law.diss_hc >= 0


@pytest.mark.parametrize("body", ["cup", "box"])
def test_recorded_arm_work_reaches_solver_in_both_directions(body, renderer):
    obs = observation(body, velocity=.045, energy=.0034)
    a, b, table = renderer._contact_geometry(obs)
    mats = material(a.material), material(b.material)
    def contact(speed, work):
        return model.compile_two_body_impact_plan(*mats, a, b, [model.ImpactEvent(.005, speed, energy_j=work)],
                                                  table, obs.contact_kd).contacts

    reduced = contact(.045, None)[0].mass_eff_kg
    work_speed = math.sqrt(2*.0034/reduced)
    assert work_speed > .045
    for speed in (.0, .045, work_speed, 2*work_speed):
        c, = contact(speed, .0034)
        assert .5*c.mass_eff_kg*c.velocity_m_s**2 == pytest.approx(.0034, rel=1e-14)
        assert c.velocity_m_s == pytest.approx(max(speed, work_speed))
        assert c.mass_eff_kg == pytest.approx(reduced if speed <= work_speed else reduced/4)
    assert contact(.045, None)[0].velocity_m_s == .045 and not contact(.045, 0.)
    # The inferred speed drives the native force, radiation and bandwidth.
    expected = replace(obs, events=[replace(obs.events[0], v_impact_m_s=work_speed)])
    np.testing.assert_array_equal(renderer.render_mono_48k(obs)[0], renderer.render_mono_48k(expected)[0])


def test_high_work_hardwood_raw_peak(renderer):
    obs = canary_observations()["wood_strong"]
    sampled = compile_obs(replace(obs, events=[replace(obs.events[0], energy_j=.042)])).contacts[0]
    assert sampled.law.tau_c_s == pytest.approx(.000315, rel=.02)
    c, = compile_obs(obs).contacts
    assert .5*c.mass_eff_kg*c.velocity_m_s**2 == pytest.approx(.097, rel=1e-14)
    y, _ = renderer.render_mono_48k(obs)
    assert np.isfinite(y).all() and .01 < max(abs(y)) < 10**(-2/20)


def test_supported_bowl_spectrum_and_raw_headroom(renderer):
    obs = canary_observations()["nest"]
    cup, bowl, table = renderer._contact_geometry(obs)
    assert cup.support_boundary == "nested_in_vessel" and bowl.support_boundary == "table_resting"
    assert (table.shape, table.material) == ("flat_table", "hardwood")
    def ring(boundary, support):
        bank = model.compile_body_resonator(material(bowl.material), replace(bowl, support_boundary=boundary),
                                            support_table=support)
        return bank.frequency_hz[np.asarray(bank.labels) == "shell"]

    free = ring("free", table)
    held = ring("table_resting", table)
    assert min(free) < 300 < min(held)
    assert np.all(free < held) and np.all(held < ring("edge_clamped", table))
    assert np.all(ring("table_resting", replace(table, material="open_cell_foam")) < held)
    y, _ = renderer.render_mono_48k(obs)
    assert 1500 < centroid(y) < 2500 and 1-high_fraction(y, 300) < .10
    assert np.isfinite(y).all() and .01 < max(abs(y)) < 10**(-2/20)
    # Sensitivity check with the strong block's work applied to metal, then two
    # diminishing contacts during the shell ring-down.
    strikes = [replace(obs.events[0], energy_j=.097/2**i, time_s=.01+i*.015) for i in range(3)]
    stress, _ = renderer.render_mono_48k(replace(obs, events=strikes))
    assert np.isfinite(stress).all() and max(abs(stress)) < 10**(-2/20)


def test_canary_fixture_work_headroom_and_causality(renderer):
    observations = canary_observations()
    audio = {}
    for case, obs in observations.items():
        plan = compile_obs(obs)
        np.testing.assert_allclose([.5*c.mass_eff_kg*c.velocity_m_s**2 for c in plan.contacts],
                                   [ev.energy_j for ev in obs.events], rtol=1e-14, atol=0)
        audio[case], _ = renderer.render_mono_48k(obs)
        assert np.isfinite(audio[case]).all() and 0 < max(abs(audio[case])) < 10**(-2/20), case
    start = round(observations["slide_hit"].events[0].time_s*SR)
    np.testing.assert_array_equal(audio["slide_miss"][:start], audio["slide_hit"][:start])


def test_finite_slide_radiation_at_reported_power(renderer):
    obs = canary_observations()["slide_miss"]
    a, _, table = renderer._contact_geometry(obs)
    m = material(a.material)
    plan = model.compile_two_body_slide_plan(m, m, a, table, obs.contact_mu)
    assert 900 < plan.cutoff_hz < 1300 and 0 < plan.structural_share < .5
    # Compare radiated work averaged over direction. The microphone above
    # the finite tabletop receives a stronger pressure than this average.
    seed = zlib.crc32(repr((a, table)).encode())
    omni = renderer._principled_slide(obs, replace(plan, baffle_radius_m=0.), obs.slip_speed_48k,
                                     obs.power_w_48k, seed)
    emitted = 4*math.pi*np.sum(omni**2)/(model.AIR_IMPEDANCE*SR)
    assert 0 < emitted < .001*np.sum(obs.power_w_48k)/SR
    twice_loaded = model.compile_two_body_slide_plan(m, m, replace(a, mass_kg=2*a.mass_kg), table, obs.contact_mu)
    assert twice_loaded.cutoff_hz < plan.cutoff_hz
    x, y_dim, h = table.dims_m
    thick = replace(table, dims_m=(x, y_dim, 2*h), mass_kg=2*table.mass_kg)
    # Increasing the lever arm couples more tangential work into bending.
    thicker = model.compile_two_body_slide_plan(m, m, a, thick, obs.contact_mu)
    assert thicker.structural_share > plan.structural_share
    assert thicker.pressure_per_sqrt_w**2*(1-thicker.structural_share) == pytest.approx(
        plan.pressure_per_sqrt_w**2*(1-plan.structural_share))


def test_striker_only_swap_changes_force_spectrum():
    obs = observation("box")
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    ev = [model.ImpactEvent(.01, 1., energy_j=.014)]
    contacts = []
    for name in ("vulcanized_rubber", "hardwood"):
        c = model.compile_two_body_impact_plan(material(name), material(b.material),
                                               replace(a, material=name), b, ev, table).contacts[0]
        fine, _, _ = hc_reference(c.velocity_m_s, c.mass_eff_kg, c.law.k_hertz, c.law.diss_hc, 16*SR)
        spec = abs(np.fft.rfft(fine, 16384))**2
        freq = np.fft.rfftfreq(16384, 1/(16*SR))
        contacts.append((c.law.tau_c_s, np.average(freq, weights=spec)))
    assert contacts[0][0]/contacts[1][0] > 8
    assert contacts[1][1]/contacts[0][1] > 6


def test_box_modal_participation_at_arbitrary_points():
    obs = observation("box", [(0., 0., 0.), (.42*.18, 0., 0.), (.013, -.031, 0.), (0., .04, 0.)])
    plan = compile_obs(obs)
    bank = plan.body_b
    center, edge = bank.per_event_pickup_gains[:2]
    for name in ("plate_11", "cavity"):
        i = bank.labels.index(name)
        assert 20*np.log10(edge[i]/center[i]) <= -12
    assert edge[bank.labels.index("frame")] > center[bank.labels.index("frame")]
    assert abs(edge[bank.labels.index("plate_21")]) > 1e10*abs(center[bank.labels.index("plate_21")])
    assert plan.contacts[0].law.tau_c_s > plan.contacts[1].law.tau_c_s >= .001
    assert len(np.unique(bank.per_event_pickup_gains, axis=0)) == 4


def test_floor_only_swap_and_porous_compression():
    obs = observation("mat")
    a, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    ev = [model.ImpactEvent(.01, 1., energy_j=.014)]
    soft, hard = [model.compile_two_body_impact_plan(material(a.material), material(name), a,
                                                     replace(b, material=name), ev)
                  for name in ("woven_textile_mat", "hardwood")]
    c0, c1 = soft.contacts[0], hard.contacts[0]
    assert c1.law.e_star_pa > 10*c0.law.e_star_pa
    assert c0.law.tau_c_s > 2*c1.law.tau_c_s and c1.cutoff_hz > 2*c0.cutoff_hz
    assert c0.puff_pa_per_n > 0 == c1.puff_pa_per_n
    for key in ("woven_textile_mat", "open_cell_foam"):
        bank = model.compile_body_resonator(material(key), replace(b, material=key))
        assert 3 <= len(bank.labels) <= 4 and set(bank.labels) == {"compression"}
        assert max(bank.frequency_hz) < 260 and max(bank.rt60_s) <= .018 and max(1/bank.loss_eta) <= 2.5


def test_block_scale_support_coupling_and_modal_energy_bound():
    a, b, table = PBRPhysicalRenderer._contact_geometry(observation("wood"))
    m = material(a.material)
    single = model.compile_body_resonator(m, a)
    double = model.compile_body_resonator(m, replace(a, dims_m=tuple(2*d for d in a.dims_m), mass_kg=8*a.mass_kg))
    assert double.frequency_hz[0] == pytest.approx(single.frequency_hz[0]/2)
    assert 14 <= single.labels.count("weyl") <= 20
    loaded = model.compile_body_resonator(m, b, table)
    assert min(loaded.frequency_hz) < min(single.frequency_hz) and "table" in loaded.labels
    for body, bank in ((a, single), (b, loaded)):
        assert np.sum(bank.per_event_pickup_gains**2/bank.mass_kg) <= 1/(4*body.mass_kg)*(1+1e-12)


def test_vessel_mass_conservation_floor_air_and_rim(renderer):
    obs = observation("cup", [(.036, 0., .145), (0., 0., 0.)])
    _, b, _ = renderer._contact_geometry(obs)
    r, h, wall = b.dims_m
    assert b.mass_kg == pytest.approx(material("aluminum").density_kg_m3*math.pi*r*(2*h*wall+r*b.wall_thickness_m))
    bank = compile_obs(obs).body_b
    rim, floor = bank.per_event_pickup_gains
    air = bank.labels.index("air_column")
    assert bank.frequency_hz[air] == pytest.approx(343/(4*(h+.61*r)))
    for i, label in enumerate(bank.labels):
        if label in {"floor", "air_column"}:
            assert rim[i] == 0
        elif label == "shell":
            assert rim[i] > 3*floor[i]
    y, meta = renderer.render_mono_48k(obs)
    assert meta["strike_zones"] == ["rim", "inner_floor"] and np.max(abs(y)) > .001
    assert np.max(abs(y[int(.02*SR):int(.10*SR)])) > 1e-4
    first, second = np.flatnonzero(np.asarray(bank.labels) == "floor")
    assert floor[air] > 0 and floor[first] > 0 and floor[second] == 0
    off_axis = compile_obs(observation("cup", [(.3*r, 0., 0.)])).body_b
    assert off_axis.per_event_pickup_gains[0, second] > 0
    higher_kd = compile_obs(replace(obs, contact_kd=640))
    np.testing.assert_array_equal(higher_kd.body_b.rt60_s, bank.rt60_s)
    assert higher_kd.contacts[0].law.diss_hc > compile_obs(obs).contacts[0].law.diss_hc
    mounted = compile_obs(replace(obs, mount_damping_ns_m=640.)).body_b
    rings = np.where(np.asarray(bank.labels) == "shell")[0]
    assert np.all(mounted.rt60_s[rings] < bank.rt60_s[rings])
    assert mounted.rt60_s[air] == bank.rt60_s[air]


def test_symplectic_stability_impulse_and_rebound():
    for k in np.geomspace(1e5, 5e10, 9):
        for m, v in ((.002, 2.4), (.035, .15)):
            for hc in (0., .5/v, 1.4/v):
                f, rebound, peak = hc_reference(v, m, k, hc, 16*SR)
                assert np.isfinite(f).all() and min(f) >= 0 and -.001 < -rebound/v < 1.01
                assert peak <= 1.025*.5*m*v*v
                assert f.sum()/(16*SR) == pytest.approx(m*(v-rebound), rel=1e-10)
                if hc == 0:
                    assert -rebound == pytest.approx(v, rel=.005)


def test_radiated_audio_loudness_and_spectral_separation(renderer):
    y = {case: renderer.render_mono_48k(observation(case))[0] for case in ("nest", "wood", "box", "mat")}
    for audio in y.values():
        assert np.isfinite(audio).all() and .0005 < np.max(abs(audio)) < 1
    # Equal observation window and normal-work budget; use unclipped pressure audio.
    rms = lambda a: np.sqrt(np.mean(a**2))
    assert 20*np.log10(rms(y["nest"])/rms(y["wood"])) < 10
    assert high_fraction(y["wood"], 1500) > .20
    assert high_fraction(y["box"], 1500) < .1*high_fraction(y["wood"], 1500)
    # Exact Hunt-Crossley inversion for e=0.4705 realizes true b=1.60 damping (previously underdamped at 0.79).
    assert high_fraction(y["mat"], 350) < .10
    assert centroid(y["wood"]) > 2*centroid(y["box"])


def test_causal_slide_prefix_and_near_miss(renderer):
    hit = observation("wood")
    n = hit.n_samples
    load = np.full(n, 1.1)
    speed = np.full(n, .18)
    load[:300] = speed[:300] = 0
    hit = replace(hit, events=[replace(hit.events[0], time_s=.21)], load_n_48k=load, slip_speed_48k=speed)
    miss = replace(hit, events=[], seed=9999)
    y_hit, _ = renderer.render_mono_48k(hit)
    y_miss, meta = renderer.render_mono_48k(miss)
    assert meta["events_count"] == 0
    np.testing.assert_array_equal(y_hit[:int(.21*SR)], y_miss[:int(.21*SR)])
    assert np.max(abs(y_miss[:300])) == 0 < np.max(abs(y_miss[300:]))
    assert np.max(abs(y_hit-y_miss)) > .01
    a, _, table = renderer._contact_geometry(hit)
    plan = model.compile_two_body_slide_plan(material(a.material), material(table.material), a, table, hit.contact_mu)
    assert plan.strip == "poplar_wood" and len(plan.receiver.frequency_hz) == 12


def test_overlapping_contacts_and_causal_seating(renderer):
    o = observation("nest", [(0., 0., 0.), (.02, 0., .05)])
    events = [o.events[0], replace(o.events[1], time_s=.00501)]
    plan = compile_obs(replace(o, events=events))
    n = o.n_samples
    audio, f, df, pulses, deriv = renderer._principled_native(plan, n, np.ones(n))
    assert np.all(audio[:240] == 0) and np.max(abs(audio)) > 0
    np.testing.assert_allclose(f[240:240+pulses.shape[1]], pulses.sum(axis=0))
    np.testing.assert_allclose(df[240:240+deriv.shape[1]], deriv.sum(axis=0))
    assert abs(df.sum()) < 1e-8*max(abs(df))
    cup, bowl, _ = renderer._contact_geometry(o)
    decay = renderer._seating_decay(o, plan.contacts, cup, bowl)
    assert np.all(decay[:240] == 1) and 0 < decay[-1] < decay[241] <= 1
    np.testing.assert_array_equal(decay, renderer._seating_decay(o, plan.contacts[:1], cup, bowl))



def active_rms_and_peak(y, sample_rate=SR):
    """Same 25 ms, 1.8e-4 RMS activity gate as the canary report."""
    width = int(.025*sample_rate)
    frames = y[:len(y)//width*width].reshape(-1, width).astype(float)
    mean_square = np.mean(frames**2, axis=1)
    active = mean_square[mean_square > (1.8e-4)**2]
    assert active.size
    return 10*np.log10(np.mean(active)), 20*np.log10(np.max(abs(y)))


def listen_metrics(audio):
    mono = resample_poly(audio.astype(float), 1, 2)
    freq = np.fft.rfftfreq(len(mono), 2/SR)
    power = abs(np.fft.rfft(mono))**2
    def fraction(lo, hi):
        return power[(freq >= lo) & (freq < hi)].sum()/power.sum()
    return mono, np.average(freq, weights=power), fraction, active_rms_and_peak(mono, SR//2)


def test_listening_fixture_slide_and_collision(renderer):
    cases = canary_observations()
    hit = renderer.render_mono_48k(cases["slide_hit"])[0]
    miss = renderer.render_mono_48k(cases["slide_miss"])[0]
    start = round(1.096*SR)
    np.testing.assert_array_equal(hit[:start], miss[:start])
    wet = listen_metrics(hit)[0]
    dry, _, bands, (active, peak) = listen_metrics(miss)
    i = start//2
    before = np.max(abs(wet[:i]))
    window = slice(i, i+round(.020*SR/2))
    assert 20*np.log10(np.max(abs(wet[window]))/before) >= 7
    assert 20*np.log10(np.max(abs((wet-dry)[window]))/before) >= 7
    assert bands(2000, np.inf) < .025 and bands(600, 1400) > .40
    assert -54 < active < -49 and -39 < peak < -36
    for key in ("wood_light", "wood_strong"):
        _, _, fraction, _ = listen_metrics(renderer.render_mono_48k(cases[key])[0])
        assert fraction(600, 1400) > .3 and fraction(2000, np.inf) > .08


def test_moving_block_support_is_local_to_each_strike(renderer):
    # A waveform rendered through a later change of support must preserve both
    # the original strike and its ongoing ring-down exactly.
    o = observation("wood")
    n = o.n_samples
    load = np.where(np.arange(n) >= int(.19*SR), 1., 0.)
    first = replace(o, load_n_48k=load)
    later = replace(o.events[0], time_s=.20)
    both = replace(first, events=[o.events[0], later])
    a = renderer.render_mono_48k(first)[0]
    b = renderer.render_mono_48k(replace(first, events=[later]))[0]
    together = renderer.render_mono_48k(both)[0]
    np.testing.assert_array_equal(a[:int(.20*SR)], together[:int(.20*SR)])
    np.testing.assert_allclose(together, a+b, atol=1e-7, rtol=1e-6)
    flying = renderer.render_mono_48k(replace(first, load_n_48k=np.zeros(n), events=[later]))[0]
    assert np.max(abs(b-flying)) > .001


def test_cup_anchor_bands_and_floor_bloom(renderer):
    o = canary_observations()["cup"]
    y, _ = renderer.render_mono_48k(o)
    _, hz, fraction, (active, _) = listen_metrics(y)
    assert 1200 < hz < 1450 and .83 < fraction(300, 2000) < .92
    assert .08 < fraction(2000, 5000) < .16 and -37 < active < -33
    rim = listen_metrics(y[:4*SR])
    floor = listen_metrics(y[4*SR:])
    assert floor[2](450, 520) > .50 and rim[2](450, 520) < .05
    assert floor[1] < rim[1]
    bank = compile_obs(o).body_b
    ring = np.flatnonzero(np.asarray(bank.labels) == "shell")
    assert .2 < bank.rt60_s[ring[1]] < bank.rt60_s[ring[0]]


def test_rubber_skin_and_force_gated_textile_breath(renderer, monkeypatch):
    cases = canary_observations()
    center = compile_obs(cases["box_center"])
    assert center.contacts[0].skin_pa_per_n > 0 == compile_obs(cases["wood_light"]).contacts[0].skin_pa_per_n
    j = center.body_b.labels.index("plate_11")
    assert .012 <= center.body_b.rt60_s[j] <= .020
    mat = cases["mat"]
    c, = compile_obs(mat).contacts
    vent, = c.volume_radiators
    assert 220 < vent.breath_band_hz[0] < vent.breath_band_hz[1] < 600
    y, _ = renderer.render_mono_48k(mat)
    monkeypatch.setattr(PBRPhysicalRenderer, "_porous_breath", staticmethod(lambda p, band, seed: np.zeros_like(p)))
    thud, _ = renderer.render_mono_48k(mat)
    breath = y.astype(float)-thud
    assert np.all(breath[:int(c.time_s*SR)] == 0)
    assert -18 <= 20*np.log10(np.linalg.norm(breath)/np.linalg.norm(thud)) <= -16
    assert listen_metrics(breath)[2](220, 600) > .75 and high_fraction(y, 1000) < .015


def test_shell_radiation_balance_and_headroom(renderer):
    cup = observation("cup", [(.036, 0., .145), (0., 0., 0.)])
    nest = observation("nest")
    for obs, low, high in ((cup, 1000, 1800), (nest, 1500, 2600)):
        y, _ = renderer.render_mono_48k(obs)
        assert low <= centroid(y) <= high and np.max(abs(y)) < 1
        if obs is nest:
            assert -28 <= active_rms_and_peak(y)[0] <= -23
    for obs in (cup, nest, observation("wood"), observation("box"), observation("mat")):
        y, _ = renderer.render_mono_48k(obs)
        radiated_j = 4*math.pi*np.sum((y.astype(float)/GLOBAL_MIC_GAIN)**2)/(model.AIR_IMPEDANCE*SR)
        incoming_j = sum(.5*c.mass_eff_kg*c.velocity_m_s**2 for c in compile_obs(obs).contacts)
        assert 0 < radiated_j < incoming_j


def test_sealed_box_air_stiffness_and_rendered_position_contrast(renderer):
    center = observation("box")
    _, box, _ = renderer._contact_geometry(center)
    a, b, h_air = box.dims_m
    mat = material(box.material)
    bank = compile_obs(center).body_b
    fundamental = bank.frequency_hz[bank.labels.index("plate_11")]
    # Independent low-frequency check with uniform cavity pressure.
    f_dry = model._plate_f(mat, box, 1, 1)
    area = a*b/4
    m_lid = mat.density_kg_m3*a*b*box.wall_thickness_m*(3/8)**2
    air_stiffness = model.RHO_AIR*model.C_AIR**2*area**2/(a*b*h_air)
    f_lumped = np.hypot(f_dry, math.sqrt(air_stiffness/m_lid)/(2*math.pi))
    assert 640 <= fundamental <= 720 and f_dry < fundamental < f_lumped
    assert fundamental == pytest.approx(f_lumped, rel=.02)
    deeper = model.compile_body_resonator(mat, replace(box, dims_m=(a, b, 1.5*h_air)))
    assert deeper.frequency_hz[deeper.labels.index("plate_11")] < fundamental
    assert bank.frequency_hz[bank.labels.index("cavity")] > model.C_AIR/(2*h_air)

    centroids = []
    # Both strikes sample the clamped slab. The edge also excites the perimeter frame.
    for dx, low, high in ((0., 640, 720), (.42*a, 680, 780)):
        y, _ = renderer.render_mono_48k(observation("box", [(dx, 0., 0.)]))
        centroids.append(centroid(y))
        assert low <= centroids[-1] <= high
        assert high_fraction(y, 1500) < .03
        active, peak = active_rms_and_peak(y)
        assert -36 <= active <= -22 and -22 <= peak <= -8
    assert centroids[1]-centroids[0] > .03*fundamental


@pytest.mark.parametrize("thickness", [.010, .0125, .015])
def test_rigidly_backed_mat_and_ball(thickness, renderer):
    obs = observation("mat", support_dims_m=(.35, .28, thickness))
    bank = compile_obs(obs).body_b
    assert set(bank.labels) == {"compression"}
    assert len(bank.labels) in (3, 4)
    assert 115 <= min(bank.frequency_hz) <= max(bank.frequency_hz) <= 220
    assert np.all(bank.rt60_s <= .018)
    assert np.all(1/bank.loss_eta <= 2.2)
    assert np.all(np.pi*bank.frequency_hz*bank.rt60_s/np.log(1000) <= 2.2)

    # Extending the tabletop outside the local drainage patch adds no moving mass.
    wider = compile_obs(replace(obs, support_dims_m=(1., .8, thickness))).body_b
    np.testing.assert_allclose(wider.frequency_hz, bank.frequency_hz)
    np.testing.assert_allclose(wider.gain_rad, bank.gain_rad)
    y, _ = renderer.render_mono_48k(obs)
    assert 115 <= centroid(y) <= 225
    assert high_fraction(y, 1000) < .015 and high_fraction(y, 350) < .10
    active, peak = active_rms_and_peak(y)
    assert -36 <= active <= -22 and -22 <= peak <= -8

    ball, mat, _ = renderer._contact_geometry(obs)
    heavier = model.compile_body_resonator(material(mat.material), mat,
        contact_load=(replace(ball, mass_kg=2*ball.mass_kg), material(ball.material)))
    assert np.all(heavier.frequency_hz < bank.frequency_hz)


def extracted_contact(channels, *, work, speed, mass, target_mass=.065, protocol=None,
                      mount=None, config=None, rolling=False):
    """Small physical driver with the same metadata entry points as the batch renderer."""
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        events = [{"time_s": .27, "energy_j": work, "v_impact_m_s": speed}]
        driver = folder/"driver.npz"
        np.savez(driver, times=[0., .04, .24, .44], power_w=[0., .153 if rolling else 0., 0., 0.],
                 events_json=json.dumps({"events": events}))
        spec = {"specimen": {"mass_kg": mass}, "support": {"mass_kg": target_mass}}
        if mount is not None:
            spec["mount"] = {"damping_ns_m": mount}
        evidence = {}
        for name, doc in (("spec", spec), ("variant", {"protocol": protocol or {}}), ("config", config or {})):
            path = folder/(name+".json")
            path.write_text(json.dumps(doc), encoding="utf-8")
            evidence[name+"_json"] = str(path)
        return extract_scene_observation({"driver": str(driver), "scene_channels": channels,
                                          "evidence_files": evidence},
                                         {"canonical": tmp, "contacts": tmp}, .45)


def test_sphere_collision_uses_separate_rolling_surface_and_causal_work(renderer):
    obs = extracted_contact([["roll", ["phenolic_sphere", "hardwood"]],
                             ["impact", ["phenolic_sphere", "phenolic_sphere"]]],
                            work=.006, speed=.30, mass=.305, rolling=True)
    a, b, table = renderer._contact_geometry(obs)
    assert a == b and a.shape == "solid_sphere" and a.mass_kg == .305
    assert (table.material, table.shape) == ("hardwood", "flat_table")
    assert (4*math.pi/3)*a.radius_m**3*material(a.material).density_kg_m3 == pytest.approx(.305)
    contact, = compile_obs(obs).contacts
    assert .5*contact.mass_eff_kg*contact.velocity_m_s**2 == pytest.approx(.006)
    args = material(a.material), material(table.material), a, table, obs.contact_mu
    roll = model.compile_two_body_slide_plan(*args, rolling=True)
    slide = model.compile_two_body_slide_plan(*args)
    assert roll.cutoff_hz < slide.cutoff_hz and .25 <= roll.rolling_work_fraction <= .45
    obs = replace(obs, travel_speed_48k=.30*(obs.power_w_48k > 0))
    full, _ = renderer.render_mono_48k(obs)
    coast, _ = renderer.render_mono_48k(replace(obs, events=[]))
    assert not np.any(coast[obs.power_w_48k == 0])
    assert not np.any(obs.power_w_48k[math.ceil(.24*SR):])
    np.testing.assert_array_equal(full[:int(.27*SR)], coast[:int(.27*SR)])
    assert .004 < np.max(abs(coast)) and np.max(abs(full)) < 1.
    # Opposite-force dipole cancellation between identical nearby spheres
    # measures ~7.48 dB. The band guards the collision source without a
    # brittle 7.5 dB cliff.
    gain_db = 20 * np.log10(np.max(abs(full)) / np.max(abs(coast)))
    assert 7.2 <= gain_db <= 7.8
    assert 250 < centroid(coast) < 600 and high_fraction(coast, 2000) < .01
    _, _, _, (rms, peak) = listen_metrics(coast)
    assert -44 < rms < -36 and -32 < peak < -24


@pytest.mark.parametrize("ball", ["steel", "wood_medium"])
def test_planar_rolling_load_drives_support_contact_with_zero_slip(renderer, ball):
    obs = extracted_contact([["roll", [ball, "hardwood"]]], work=.006, speed=.30, mass=.12)
    a, b, table = renderer._contact_geometry(obs)
    assert a.material == ball and b == table and b.shape == "flat_table"
    # Kinematic sidecars supply load and travel instead of friction power.
    active = np.arange(obs.n_samples)/SR < .2
    obs = replace(obs, events=[], power_w_48k=np.empty(0), load_n_48k=1.2*active,
                  slip_speed_48k=np.zeros(obs.n_samples), travel_speed_48k=.25*active)
    signal, _ = renderer.render_mono_48k(obs)
    assert np.max(abs(signal)) > 1.e-5 and not np.any(signal[~active])
    silent, _ = renderer.render_mono_48k(replace(obs, power_w_48k=np.zeros(obs.n_samples)))
    assert not np.any(silent)


@pytest.mark.parametrize("name", ["porcelain", "ceramic", "glass"])
def test_mass_conserving_dish_geometry_and_clink(renderer, name):
    obs = extracted_contact([["impact", [name, "stainless_steel"]]], work=.080, speed=1., mass=.097)
    a, _, _ = renderer._contact_geometry(obs)
    for dish in (a, renderer._contact_geometry(replace(obs, secondary_material=name, target_mass_kg=.097))[1]):
        radius, height, gauge = dish.dims_m
        assert dish.shape == "thin_bowl_shell" and height/radius == pytest.approx(.28)
        assert material(name).density_kg_m3*math.pi*(radius**2+height**2)*gauge == pytest.approx(.097)
    dims = (.05, .04, .02)
    explicit = replace(obs, specimen_dims_m=dims, support_dims_m=dims, secondary_material=name)
    assert all(g.shape == "solid_block" and g.dims_m == dims for g in renderer._contact_geometry(explicit)[:2])
    signal, _ = renderer.render_mono_48k(obs)
    assert 1200 < listen_metrics(signal)[1] < 4500
    assert .03 < np.max(abs(signal)) < .95


@pytest.mark.parametrize(("striker", "work"), [("hardwood", .055), ("steel", .022)])
def test_backed_elastomer_pad_landing_and_free_boundary(renderer, striker, work):
    obs = extracted_contact([["impact", [striker, "vulcanized_rubber"]]], work=work, speed=1., mass=.10)
    a, b, table = renderer._contact_geometry(obs)
    plan = compile_obs(obs)
    assert plan.body_b.labels == ("pad_shear",)
    port, = plan.contacts[0].volume_radiators
    assert 100 < port.frequency_hz < 500 and port.puff_pa_per_n == 0
    free = model.compile_two_body_impact_plan(material(striker), material(b.material), a,
                 replace(b, support_boundary="free"), [model.ImpactEvent(.01, 1., energy_j=work)], table)
    assert not free.contacts[0].volume_radiators
    signal, _ = renderer.render_mono_48k(obs)
    _, center, band, (active, _) = listen_metrics(signal)
    assert -44 < active < -32 and 180 < center < 420 and band(1500, 12000) < .01


def test_mount_excess_damping_is_persistent_and_respects_explicit_zero(renderer):
    def cup(kd, mount=None):
        return extracted_contact([["impact", ["aluminum", "steel"]]], work=.003525, speed=.0454, mass=.14,
                                 protocol={"contact_meter": "cup rim", "contact_materials": {"Support": {"kd": kd}}},
                                 mount=mount)
    bare, damped = cup(320), cup(650)
    assert [c.mount_damping_ns_m for c in (bare, cup(350), damped, cup(650, 0), cup(650, 80))] == [0, 0, 330, 0, 80]
    bare_bank, damped_bank = compile_obs(bare).body_b, compile_obs(damped).body_b
    rim = bare_bank.labels.index("shell")
    assert damped_bank.rt60_s[rim] < bare_bank.rt60_s[rim]/2
    tail = slice(round(.32*SR), None)
    plain = renderer.render_mono_48k(bare)[0][tail]
    mounted = renderer.render_mono_48k(damped)[0][tail]
    assert np.linalg.norm(mounted) < .5*np.linalg.norm(plain)


@pytest.mark.parametrize("point", [(0., 0., 0.), (.42*.18, 0., 0.), (.42*.18, .42*.14, 0.)])
def test_hard_strike_bandlimits_box_volume_pressure(renderer, point):
    obs = replace(observation("box", [point], energy=.0058, velocity=.045, mass_kg=.07),
                  secondary_material="aluminum")
    plan = compile_obs(obs)
    contact, = plan.contacts
    assert all(port.coherent_bandwidth_hz < contact.cutoff_hz for port in contact.volume_radiators)
    signal, _ = renderer.render_mono_48k(obs)
    bypass = replace(contact, volume_radiators=tuple(port._replace(coherent_bandwidth_hz=math.inf)
                                                     for port in contact.volume_radiators))
    modal, _, _, force, df = renderer._principled_native(plan, obs.n_samples, np.ones(obs.n_samples))
    a, _, table = renderer._contact_geometry(obs)
    renderer._radiate_contacts(modal, replace(plan, contacts=(bypass,)), force, df, zlib.crc32(repr((a, table)).encode()))
    assert .1 < np.max(abs(signal)) < .9
    # Signed lid modes can cancel in the unfiltered sum. Measure diffraction
    # on each pressure transfer, keeping modal and direct paths out of the comparison.
    for port in contact.volume_radiators:
        test_contact = replace(contact, volume_radiators=(port,), direct_pa_per_n_s=0., texture_pa_per_n=0.)
        filtered, raw = np.zeros_like(modal), np.zeros_like(modal)
        unfiltered = replace(test_contact, volume_radiators=(port._replace(coherent_bandwidth_hz=math.inf),))
        for dst, src in ((filtered,test_contact),(raw,unfiltered)):
            renderer._radiate_contacts(dst, replace(plan, contacts=(src,)), force, df, 0)
        f, powers = spectral(filtered)
        mask = f > 2*port.coherent_bandwidth_hz
        assert powers[mask].sum() < .3*spectral(raw)[1][mask].sum()


def test_high_energy_shell_nesting_and_stone_tread_headroom(renderer):
    nest = canary_observations()["nest"]
    first = nest.events[0]
    nest = replace(nest, events=[replace(first, energy_j=.50, time_s=.02),
                                 replace(first, energy_j=.06, time_s=.153)])
    # Metal sphere on successively lower, rigid stone treads.
    radius = (3*.10/(4*math.pi*material("steel").density_kg_m3))**(1/3)
    tread = extracted_contact([["impact", ["steel", "mineral_stone"]]], work=.14, speed=1., mass=.10,
                              config={"scene": {"specimen": {"spawn": {"radius": radius}}}})
    assert renderer._contact_geometry(tread)[0].shape == "solid_sphere"
    tread = replace(tread, events=[replace(tread.events[0], energy_j=e, time_s=s)
                                    for e, s in ((.14, .03), (.07, .17), (.035, .32))])
    for obs in (nest, tread):
        signal, _ = renderer.render_mono_48k(obs)
        assert np.isfinite(signal).all() and .05 < np.max(abs(signal)) < .95
        contact = compile_obs(obs).contacts[0]
        assert .5*contact.mass_eff_kg*contact.velocity_m_s**2 == pytest.approx(obs.events[0].energy_j)



def guided_observation(mode, moving, surface):
    n = SR//2
    return CausalSceneObservation("planar_guided_slide", n/SR, n, 123, primary_material=moving,
                                 secondary_material=surface, slide_submode=mode, support_length_m=.35,
                                 load_n_48k=np.full(n, 3.), slip_speed_48k=np.full(n, .12))


@pytest.mark.parametrize(("mode", "moving", "surface", "low", "high"), [
    ("planar", "hardwood", "wood_medium", 750, 1250),
    ("wood_spin", "hardwood", "wood_medium", 750, 1250),
    ("spatula", "aluminum", "steel", 1800, 3200),
    ("stylus", "aluminum", "hardwood", 1800, 3200),
    ("abrasive", "mineral_stone", "hardwood", 1800, 3500),
    ("soft_wipe", "soft_foam", "porcelain", 900, 1800),
    ("brush_sweep", "brush_bristle", "hardwood", 1800, 3500)])
def test_guided_friction_materials_and_bandwidth(renderer, mode, moving, surface, low, high):
    obs = guided_observation(mode, moving, surface)
    a, b, table = renderer._contact_geometry(obs)
    assert b == table and b.material == surface
    slide = model.compile_two_body_slide_plan(material(moving), material(surface), a, b, obs.contact_mu, guided=True)
    if mode == "abrasive":
        assert slide.strip == "sandpaper" and a.contact_radius_m == material(moving).surface_roughness_m
    if mode in {"spatula", "stylus"}:
        assert .002 <= a.contact_radius_m <= .004 and 1800 < slide.cutoff_hz < 3200
        assert len(slide.receiver.frequency_hz) > len(model.compile_body_resonator(material(surface), b).frequency_hz)
    signal, meta = renderer.render_mono_48k(obs)
    _, center, band, (active, _) = listen_metrics(signal)
    assert low < center < high and band(6000, 12000) < .02
    assert meta["slide_surface_material"] == surface
    if mode in {"planar", "wood_spin"}:
        assert -36 < active < -28


@pytest.mark.parametrize(("mode", "moving", "surface", "role"), [
    ("stylus", "aluminum", "hardwood", "rail_clank"),
    ("seam_cross", "hardwood", "aluminum", "seam_tick"),
    ("ridged_scrape", "aluminum", "steel", "ridge_tooth")])
def test_guided_discrete_work_is_causal(renderer, mode, moving, surface, role):
    obs = guided_observation(mode, moving, surface)
    event = DiscreteStrikeEvent(.30, .00065, .14, .0002, event_role=role)
    dry, _ = renderer.render_mono_48k(obs)
    wet, meta = renderer.render_mono_48k(replace(obs, events=[event]))
    at = round(.30*SR)
    np.testing.assert_array_equal(dry[:at], wet[:at])
    assert meta["events_count"] == 1 and meta["tau_c_s"][0] > 0
    assert np.max(abs(wet[at:]-dry[at:])) > .001


@pytest.mark.parametrize(("joint", "moving", "surface", "low", "high"), [
    ("wood_drawer", "wood_drawer_runner", "wood_medium", 850, 1400),
    ("tape_measure", "steel", "rigid_chute", 2000, 3200)])
def test_joint_runner_or_strip_and_stop(renderer, joint, moving, surface, low, high):
    obs = replace(guided_observation("planar", moving, surface), mechanism_kind="joint_lugre_and_seal",
                  joint_submode=joint)
    if joint == "tape_measure":
        obs = replace(obs, power_w_48k=np.full(obs.n_samples, .085), slip_speed_48k=np.empty(0), load_n_48k=np.empty(0))
    coast, _ = renderer.render_mono_48k(obs)
    assert low < listen_metrics(coast)[1] < high
    event = DiscreteStrikeEvent(.3, .001, .2, .00015, event_role="stop")
    full, meta = renderer.render_mono_48k(replace(obs, events=[event]))
    np.testing.assert_array_equal(coast[:int(.3*SR)], full[:int(.3*SR)])
    assert meta["events_count"] == 1 and np.max(abs(full-coast)) > .006


@pytest.mark.parametrize(("joint", "key", "old_gain", "old_db", "target"), [
    ("hinge", "lubricated_hinge_bearing", 260., -51.1, (-40., -36.)),
    ("interference_plug", "copper_spring", 210., -45., (-38., -34.))])
def test_joint_mount_reads_native_velocity_in_si(renderer, monkeypatch, joint, key, old_gain, old_db, target):
    # Isolate the mounting transfer from the platform-specific SDT library.
    # A known 600 Hz sliding velocity represents the legacy working level.
    obs = replace(guided_observation("planar", key, "steel"), joint_submode=joint,
                  mechanism_kind="joint_lugre_and_seal")
    velocity = math.sqrt(2)*10**(old_db/20)/old_gain*np.sin(2*np.pi*600*np.arange(obs.n_samples)/SR)
    def velocity_probe(**kwargs):
        assert kwargs["mat_key"] == key
        return velocity.copy()
    monkeypatch.setattr(renderer, "_call_lugre_c", velocity_probe)
    monkeypatch.setattr(renderer, "_render_modal_impacts", lambda *args, **kw: np.zeros(obs.n_samples))
    signal, _ = renderer.render_mono_48k(obs)
    _, center, band, (level, _) = listen_metrics(signal)
    assert target[0] < level < target[1] and abs(center-600) < 5 and band(2000, 12000) < .001



def test_rolling_sidecar_distinguishes_meter_stop_from_missing_meter(renderer):
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        root = Path(folder)
        times = np.arange(12)*.025
        sidecar = root/"contact.npz"
        np.savez(sidecar, times=times, support_load_n=np.full(12, 1.8), slip_speed_m_s=np.zeros(12),
                 rotational_surface_speed_m_s=np.full(12, .30))
        driver = root/"roll_driver.npz"
        row = {"driver": str(driver), "contact_npz_path": str(sidecar), "scene_channels": [["roll", ["wood", "hardwood"]]]}
        resources = {"canonical": folder, "contacts": folder}
        power = np.where((times >= .05) & (times < .15), .15, 0.)
        for source in ("rolling_dissipation", "none"):
            np.savez(driver, times=times, power_w=power if source != "none" else np.zeros_like(power),
                     events_json=json.dumps({"power_source": source}))
            obs = extract_scene_observation(row, resources, .30)
            signal, _ = renderer.render_mono_48k(obs)
            if source == "none":
                assert not len(obs.power_w_48k) and np.max(abs(signal[int(.20*SR):])) > .004
            else:
                assert len(obs.power_w_48k) == obs.n_samples
                assert np.any(signal) and not np.any(signal[obs.power_w_48k == 0.])


def test_cantilever_pressure_uses_tip_work_and_is_independent_of_future_power(renderer, monkeypatch):
    obs = replace(guided_observation("planar", "steel", "steel"), mechanism_kind="joint_lugre_and_seal",
                  joint_submode="cantilever_pluck", events=[DiscreteStrikeEvent(.05, .002, .42, .00012)],
                  power_w_48k=np.ones(SR//2))
    # Calibrated native-body output probe at the audit's reported peak.
    at = int(.05*SR)
    tip = np.zeros(obs.n_samples)
    tip[at:] = .95*np.arctanh(10**(-2.3/20)/.95)*np.exp(-np.arange(len(tip)-at)/(.03*SR))
    monkeypatch.setattr(renderer, "_render_modal_impacts", lambda *args, **kw: tip.copy())
    signal, _ = renderer.render_mono_48k(obs)
    assert -7 < 20*np.log10(max(abs(signal))) < -5
    future = obs.power_w_48k.copy()
    future[int(.4*SR):] *= 20
    np.testing.assert_array_equal(signal, renderer.render_mono_48k(replace(obs, power_w_48k=future))[0])

