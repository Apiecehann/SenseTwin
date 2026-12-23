"""Contact law and impulse invariants for production plans."""

from dataclasses import replace
import math
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.contact import (
    compute_two_body_contact_law,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from reference_kernel import hc_reference
from physical_fixtures import (
    ROOT,
    renderer as renderer,
    compile_obs,
    observation,
    _rail_strike,
    _resting_block_pair,
)


@pytest.mark.parametrize(
    ("case", "elo", "ehi", "tlo", "thi"),
    [
        ("nest", 80e9, 120e9, 0.001, 0.08),
        ("wood", 3.5e9, 10e9, 0.08, 0.25),
        # Recoil of the loaded cell gives 0.197 and 0.560 ms.
        ("box", 6e6, 20e6, 0.18, 0.60),
        ("mat", 0.15e6, 1e6, 2.8, 7.5),
    ],
    ids=["nest", "wood", "box", "mat"],
)
def test_two_body_contact_law_matches_hertz_series(case, elo, ehi, tlo, thi):
    obs = observation(case, [(0.0, 0.0, 0.0), (0.42 * 0.18, 0.0, 0.0)])
    a, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    for c in compile_obs(obs).contacts:
        law = c.law
        assert elo < law.e_star_pa < ehi and tlo < law.tau_c_s * 1000 < thi
        mass = c.pulse_mass_kg or c.mass_eff_kg
        bare = compute_two_body_contact_law(
            material(a.material),
            material(b.material),
            a,
            b,
            c.velocity_m_s,
            mass,
        )
        radius = 1 / (1 / a.curvature_m + 1 / b.curvature_m)
        expected_k = 4 / 3 * bare.e_star_pa * math.sqrt(radius)
        assert bare.k_hertz == pytest.approx(expected_k)
        scale = mass**2 / (radius * bare.e_star_pa**2 * c.velocity_m_s)
        assert bare.tau_c_s == pytest.approx(2.87 * scale**0.2)
        assert law.k_hertz <= bare.k_hertz and law.diss_hc >= 0


@pytest.mark.parametrize("body", ["cup", "box"])
def test_contact_solver_reconciles_work_with_speed(body, renderer):
    obs = observation(body, velocity=0.045, energy=0.0034)
    a, b, table = renderer._contact_geometry(obs)
    mats = material(a.material), material(b.material)

    def contact(speed, work):
        return compile_two_body_impact_plan(
            *mats,
            a,
            b,
            [ImpactEvent(0.005, speed, energy_j=work)],
            table,
            obs.contact_kd,
        ).contacts

    reduced = contact(0.045, None)[0].mass_eff_kg
    work_speed = math.sqrt(2 * 0.0034 / reduced)
    assert work_speed > 0.045
    for speed in (0.0, 0.045, work_speed, 2 * work_speed):
        (c,) = contact(speed, 0.0034)
        assert 0.5 * c.mass_eff_kg * c.velocity_m_s**2 == pytest.approx(
            0.0034, rel=1e-14
        )
        assert c.velocity_m_s == pytest.approx(max(speed, work_speed))
        assert c.mass_eff_kg == pytest.approx(
            reduced if speed <= work_speed else reduced / 4
        )
    assert contact(0.045, None)[0].velocity_m_s == 0.045 and not contact(
        0.045, 0.0
    )
    # The inferred speed drives the native force, radiation and bandwidth.
    expected = replace(
        obs, events=[replace(obs.events[0], v_impact_m_s=work_speed)]
    )
    np.testing.assert_array_equal(
        renderer.render_stream_window(obs)[0],
        renderer.render_stream_window(expected)[0],
    )


def test_symplectic_contact_integrator_is_stable():
    for k in np.geomspace(1e5, 5e10, 9):
        for m, v in ((0.002, 2.4), (0.035, 0.15)):
            _verify_rebound(k, m, v)


def _verify_rebound(k, m, v):
    for hc in (0.0, 0.5 / v, 1.4 / v):
        f, rebound, peak = hc_reference(v, m, k, hc, 16 * SR)
        assert (
            np.isfinite(f).all()
            and min(f) >= 0
            and -0.001 < -rebound / v < 1.01
        )
        assert peak <= 1.025 * 0.5 * m * v * v
        assert f.sum() / (16 * SR) == pytest.approx(
            m * (v - rebound), rel=1e-10
        )
        if hc == 0:
            assert -rebound == pytest.approx(v, rel=0.005)


def test_damped_contact_fits_native_force_stride(renderer):
    rub = material("elastic_rubber")
    mat = material("woven_textile_mat")
    ball = BodyGeometrySpec(
        rub.name, "solid_sphere", 0.14, (0.032, 0.032, 0.032)
    )
    pad = BodyGeometrySpec(
        mat.name,
        "porous_mat",
        0.5,
        (0.4, 0.4, 0.0125),
        is_static=True,
        support_boundary="fixed_static",
    )
    plan_b = compile_two_body_impact_plan(
        rub,
        mat,
        ball,
        pad,
        [ImpactEvent(0.01, 1.0, (0.0, 0.0, 0.0), 0.07)],
        contact_kd=600.0,
    )
    assert plan_b.contacts[0].law.diss_hc > 50.0
    audio, _, _, _, _ = renderer._principled_native(
        plan_b, SR // 2, np.ones(SR // 2)
    )
    assert np.all(np.isfinite(audio)) and float(np.max(np.abs(audio))) > 0.0
    for cand in (
        ROOT / "build" / "libsdt_pbr_fluid.so",
        ROOT / ".pytest_cache" / "native66" / "pbr.dll",
    ):
        if cand.exists():
            real_r = PBRPhysicalRenderer(renderer.lib, cand)
            a_real, _, _, _, _ = real_r._principled_native(
                plan_b, SR // 2, np.ones(SR // 2)
            )
            assert (
                np.all(np.isfinite(a_real))
                and float(np.max(np.abs(a_real))) > 0.0
            )
            break


def _plate_strikes(events):
    al = material("aluminum")
    plate = BodyGeometrySpec(
        al.name, "flat_plate", 0.432, (0.4, 0.4, 0.001), 0.001, "edge_clamped"
    )
    striker = BodyGeometrySpec(al.name, "solid_sphere", 0.432, (0.03,) * 3)
    return compile_two_body_impact_plan(al, al, striker, plate, events)


def test_simultaneous_strikes_stay_within_energy(renderer):
    evs = [ImpactEvent(0.01, 1.0, (0.001 * i, 0.0, 0.0)) for i in range(8)] + [
        ImpactEvent(0.01, 0.001, (0.18 - 0.001 * i, 0.18, 0.0))
        for i in range(8)
    ]
    plan = _plate_strikes(evs)
    mass = np.array([c.mass_eff_kg for c in plan.contacts])
    speed = np.array([c.velocity_m_s for c in plan.contacts])
    incoming = 0.5 * mass @ speed**2
    # In the elastic limit every loaded contact reverses its relative
    # speed after receiving twice its compression impulse.
    impulse = 2 * speed * [c.pulse_mass_kg for c in plan.contacts]
    # All sites share the striker's motion. Compression at the fast
    # contacts separates the slower sites before they receive impulse.
    loaded = impulse > 0.
    np.testing.assert_array_equal(loaded, [True] * 8 + [False] * 8)
    assert np.all(impulse[~loaded] == 0.)
    out = speed - impulse / mass
    relative = out.copy()
    modal = 0.0
    for bank in (plan.body_a, plan.body_b):
        drive = bank.per_event_pickup_gains
        velocity = impulse @ drive / bank.mass_kg
        relative -= drive @ velocity
        modal += 0.5 * bank.mass_kg @ velocity**2
    np.testing.assert_allclose(
        relative[loaded], -speed[loaded], atol=1.0e-13)
    assert np.all(relative[~loaded] < -speed[~loaded])
    assert 0.0 < modal <= incoming
    assert modal + 0.5 * mass @ out**2 == pytest.approx(incoming)
    _, pulses, _ = renderer._prepare_principled_pulses(plan, SR, None)
    actual = pulses.sum(axis=1) / SR
    assert np.all(actual[loaded] > 0.5 * impulse[loaded])
    assert np.all(actual <= impulse)
    assert not np.any(pulses[~loaded])


def test_separating_point_takes_no_impulse(renderer):
    strong = ImpactEvent(0.01, 1.0)
    weak = ImpactEvent(0.01, 0.001, (0.001, 0.0, 0.0))
    plan = _plate_strikes([strong, weak])
    first, second = plan.contacts
    assert second.pulse_mass_kg == 0.0
    _, force, slope = renderer._prepare_principled_pulses(plan, SR, None)
    alone = _plate_strikes([strong])
    _, single, _ = renderer._prepare_principled_pulses(alone, SR, None)
    assert force[0].sum() == pytest.approx(single.sum())
    assert force[0].sum() > 0
    assert not np.any(force[1]) and not np.any(slope[1])
    bank = plan.body_b
    a, b = bank.per_event_pickup_gains
    mass = first.pulse_mass_kg or first.mass_eff_kg
    motion = (a / bank.mass_kg) @ b * mass
    assert motion * first.velocity_m_s > weak.v_impact_m_s


def test_coincident_prescribed_pulse_keeps_its_impulse(renderer):
    strong = ImpactEvent(0.01, 1.0)
    load = (0.001, 0.001, 2.0)
    weak = ImpactEvent(0.01, 0.001, (0.001, 0.0, 0.0), measured_load=load)
    plan = _plate_strikes([strong, weak])
    assert plan.contacts[1].pulse_mass_kg is None
    _, force, _ = renderer._prepare_principled_pulses(plan, SR, None)
    assert force[1].sum() / SR == pytest.approx(load[0], rel=1.0e-14)


def test_strike_boundary_separates_contacts():
    al, wd, tab, ba, bb = _resting_block_pair()
    p_bnd = compile_two_body_impact_plan(
        al,
        wd,
        ba,
        bb,
        [
            ImpactEvent(0.0099996, 1.0, (0.0, 0.0, 0.0)),
            ImpactEvent(0.0100004, 1.0, (0.0, 0.0, 0.0)),
        ],
    )
    assert len(p_bnd.contacts) == 2


def test_strike_response_ignores_later_hold():
    al, wd, punch, board, e_nohold, p1 = _rail_strike()
    e_laterhold = replace(
        e_nohold, load_intervals=((0.080, 0.010, 20.0, 2.0e-6),)
    )
    p2 = compile_two_body_impact_plan(
        al, wd, punch, board, [e_laterhold], resolved_geometry=True
    )
    assert p1.contacts[0].law.tau_c_s == pytest.approx(
        p2.contacts[0].law.tau_c_s, rel=1.0e-12
    )
    np.testing.assert_allclose(
        p1.body_b.per_event_pickup_gains,
        p2.body_b.per_event_pickup_gains,
        rtol=1.0e-12,
    )


def test_impact_planner_event_annotation_resolves():
    from collections.abc import Sequence
    from typing import get_type_hints

    assert (
        get_type_hints(compile_two_body_impact_plan)["events"]
        == Sequence[ImpactEvent]
    )
