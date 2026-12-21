"""Contact law and impulse invariants for production plans."""
from dataclasses import replace
import math
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.physics.impact import ImpactEvent, compile_two_body_impact_plan
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.contact import compute_two_body_contact_law
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import PBRPhysicalRenderer
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material as material
from reference_kernel import hc_reference
from physical_fixtures import (
    MECHANISMS,
    ROOT,
    canary_observations,
    compile_obs,
    observation,
    renderer,
    _rail_strike,
    _resting_block_pair,
)


@pytest.mark.parametrize(("case", "elo", "ehi", "tlo", "thi"), [
    ("nest", 80e9, 120e9, .001, .08),
    ("wood", 3.5e9, 10e9, .08, .25),
    ("box", 6e6, 20e6, .7, 1.25),
    ("mat", .15e6, 1e6, 2.8, 7.5),
], ids=["nest", "wood", "box", "mat"])
def test_two_body_contact_law_matches_hertz_series(case, elo, ehi, tlo, thi):
    obs = observation(case, [(0., 0., 0.), (.42*.18, 0., 0.)])
    a, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    for c in compile_obs(obs).contacts:
        law = c.law
        assert elo < law.e_star_pa < ehi and tlo < law.tau_c_s*1000 < thi
        mass = c.pulse_mass_kg or c.mass_eff_kg
        bare = compute_two_body_contact_law(
            material(a.material), material(b.material),
            a, b, c.velocity_m_s, mass)
        radius = 1/(1/a.curvature_m+1/b.curvature_m)
        expected_k = 4/3*bare.e_star_pa*math.sqrt(radius)
        assert bare.k_hertz == pytest.approx(expected_k)
        scale = mass**2 / (radius * bare.e_star_pa**2 * c.velocity_m_s)
        assert bare.tau_c_s == pytest.approx(2.87 * scale**.2)
        assert law.k_hertz <= bare.k_hertz and law.diss_hc >= 0


@pytest.mark.parametrize("body", ["cup", "box"])
def test_contact_solver_reconciles_work_with_speed(body, renderer):
    obs = observation(body, velocity=.045, energy=.0034)
    a, b, table = renderer._contact_geometry(obs)
    mats = material(a.material), material(b.material)
    def contact(speed, work):
        return compile_two_body_impact_plan(*mats, a, b, [ImpactEvent(.005, speed, energy_j=work)],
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
    np.testing.assert_array_equal(renderer.render_stream_window(obs)[0], renderer.render_stream_window(expected)[0])


def test_strong_hardwood_strike_contact_time(renderer):
    obs = canary_observations()["wood_strong"]
    sampled = compile_obs(replace(obs, events=[replace(obs.events[0], energy_j=.042)])).contacts[0]
    assert sampled.law.tau_c_s == pytest.approx(.000315, rel=.02)
    c, = compile_obs(obs).contacts
    assert .5*c.mass_eff_kg*c.velocity_m_s**2 == pytest.approx(.097, rel=1e-14)


def test_striker_material_changes_force_spectrum():
    obs = observation("box")
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    ev = [ImpactEvent(.01, 1., energy_j=.014)]
    contacts = []
    for name in ("vulcanized_rubber", "hardwood"):
        c = compile_two_body_impact_plan(material(name), material(b.material),
                                               replace(a, material=name), b, ev, table).contacts[0]
        fine, _, _ = hc_reference(
            c.velocity_m_s, c.pulse_mass_kg, c.law.k_hertz,
            c.law.diss_hc, 16*SR)
        spec = abs(np.fft.rfft(fine, 16384))**2
        freq = np.fft.rfftfreq(16384, 1/(16*SR))
        contacts.append((c.law.tau_c_s, np.average(freq, weights=spec)))
    assert contacts[0][0]/contacts[1][0] > 8
    assert contacts[1][1]/contacts[0][1] > 6


def test_floor_material_sets_contact_response():
    obs = observation("mat")
    a, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    ev = [ImpactEvent(.01, 1., energy_j=.014)]
    soft, hard = [compile_two_body_impact_plan(material(a.material), material(name), a,
                                                     replace(b, material=name), ev)
                  for name in ("woven_textile_mat", "hardwood")]
    c0, c1 = soft.contacts[0], hard.contacts[0]
    assert c1.law.e_star_pa > 10*c0.law.e_star_pa
    assert c0.law.tau_c_s > 2*c1.law.tau_c_s and c1.cutoff_hz > 2*c0.cutoff_hz
    assert c0.puff_pa_per_n > 0 == c1.puff_pa_per_n


def test_contact_kd_changes_dissipation_not_ring():
    obs = observation("cup", [(.036, 0., .145), (0., 0., 0.)])
    bank = compile_obs(obs).body_b
    higher_kd = compile_obs(replace(obs, contact_kd=640))
    np.testing.assert_array_equal(higher_kd.body_b.rt60_s, bank.rt60_s)
    assert higher_kd.contacts[0].law.diss_hc > compile_obs(obs).contacts[0].law.diss_hc


def test_mount_damping_shortens_shell_ring():
    obs = observation("cup", [(.036, 0., .145), (0., 0., 0.)])
    bank = compile_obs(obs).body_b
    mounted = compile_obs(replace(obs, mount_damping_ns_m=640.)).body_b
    rings = np.where(np.asarray(bank.labels) == "shell")[0]
    air = bank.labels.index("air_column")
    assert np.all(mounted.rt60_s[rings] < bank.rt60_s[rings])
    assert mounted.rt60_s[air] <= bank.rt60_s[air] * (1.0 + 1.0e-12)


def test_symplectic_contact_integrator_is_stable():
    for k in np.geomspace(1e5, 5e10, 9):
        for m, v in ((.002, 2.4), (.035, .15)):
            for hc in (0., .5/v, 1.4/v):
                f, rebound, peak = hc_reference(v, m, k, hc, 16*SR)
                assert np.isfinite(f).all() and min(f) >= 0 and -.001 < -rebound/v < 1.01
                assert peak <= 1.025*.5*m*v*v
                assert f.sum()/(16*SR) == pytest.approx(m*(v-rebound), rel=1e-10)
                if hc == 0:
                    assert -rebound == pytest.approx(v, rel=.005)


def test_damped_contact_fits_native_force_stride(renderer):
    rub = material("elastic_rubber")
    mat = material("woven_textile_mat")
    ball = BodyGeometrySpec(rub.name, "solid_sphere", 0.14, (0.032, 0.032, 0.032))
    pad = BodyGeometrySpec(mat.name, "porous_mat", 0.5, (0.4, 0.4, 0.0125), is_static=True, support_boundary="fixed_static")
    plan_b = compile_two_body_impact_plan(rub, mat, ball, pad, [ImpactEvent(0.01, 1.0, (0.0, 0.0, 0.0), 0.07)], contact_kd=600.0)
    assert plan_b.contacts[0].law.diss_hc > 50.0
    audio, _, _, _, _ = renderer._principled_native(plan_b, SR // 2, np.ones(SR // 2))
    assert np.all(np.isfinite(audio)) and float(np.max(np.abs(audio))) > 0.0
    for cand in (ROOT / "build" / "libsdt_pbr_fluid.so", ROOT / ".pytest_cache" / "native66" / "pbr.dll"):
        if cand.exists():
            real_r = PBRPhysicalRenderer(renderer.lib, cand)
            a_real, _, _, _, _ = real_r._principled_native(plan_b, SR // 2, np.ones(SR // 2))
            assert np.all(np.isfinite(a_real)) and float(np.max(np.abs(a_real))) > 0.0
            break


def test_simultaneous_strikes_stay_within_energy():
    al = material("aluminum")
    plate = BodyGeometrySpec(al.name, "flat_plate", 0.432, (0.4, 0.4, 0.001), 0.001, "edge_clamped")
    striker = BodyGeometrySpec(al.name, "solid_sphere", 0.432, (0.03, 0.03, 0.03))
    evs = (
        [ImpactEvent(0.01, 1.0, (0.001 * i, 0.0, 0.0)) for i in range(8)]
        + [ImpactEvent(0.01, 0.001, (0.18 - 0.001 * i, 0.18, 0.0)) for i in range(8)]
    )
    p_un = compile_two_body_impact_plan(al, al, striker, plate, evs)
    e_in_tot = sum(0.5 * c.mass_eff_kg * c.velocity_m_s ** 2 for c in p_un.contacts)
    imps = np.array([c.mass_eff_kg * c.velocity_m_s for c in p_un.contacts])
    # Worst-case elastic rebound (2*I): total modal kinetic energy across both banks stays below the input energy.
    e_mod_max = 0.0
    for bk in (p_un.body_a, p_un.body_b):
        if len(bk.mass_kg):
            g_w = (imps[:, None] * bk.per_event_pickup_gains).sum(axis=0)
            e_mod_max += 2.0 * float(np.sum(g_w ** 2 / bk.mass_kg))
    assert e_mod_max <= e_in_tot * 1.01


def test_strike_boundary_separates_contacts():
    al, wd, tab, ba, bb = _resting_block_pair()
    p_bnd = compile_two_body_impact_plan(
        al, wd, ba, bb,
        [ImpactEvent(0.0099996, 1.0, (0.0, 0.0, 0.0)), ImpactEvent(0.0100004, 1.0, (0.0, 0.0, 0.0))],
    )
    assert len(p_bnd.contacts) == 2


def test_strike_response_ignores_later_hold():
    al, wd, punch, board, e_nohold, p1 = _rail_strike()
    e_laterhold = replace(e_nohold, load_intervals=((0.080, 0.010, 20.0, 2.0e-6),))
    p2 = compile_two_body_impact_plan(al, wd, punch, board, [e_laterhold], resolved_geometry=True)
    assert p1.contacts[0].law.tau_c_s == pytest.approx(p2.contacts[0].law.tau_c_s, rel=1.0e-12)
    np.testing.assert_allclose(p1.body_b.per_event_pickup_gains, p2.body_b.per_event_pickup_gains, rtol=1.0e-12)


def test_impact_planner_event_annotation_resolves():
    from collections.abc import Sequence
    from typing import get_type_hints

    assert get_type_hints(compile_two_body_impact_plan)["events"] == Sequence[ImpactEvent]
