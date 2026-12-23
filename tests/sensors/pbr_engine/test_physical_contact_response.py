"""Material and surface response of generated strikes."""

from dataclasses import replace
import math
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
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
    renderer as renderer,
    canary_observations,
    compile_obs,
    observation,
)


def test_strong_hardwood_strike_contact_time(renderer):
    obs = canary_observations()["wood_strong"]
    sampled = compile_obs(
        replace(obs, events=[replace(obs.events[0], energy_j=0.042)])
    ).contacts[0]
    assert sampled.law.tau_c_s == pytest.approx(0.000315, rel=0.02)
    (c,) = compile_obs(obs).contacts
    assert 0.5 * c.mass_eff_kg * c.velocity_m_s**2 == pytest.approx(
        0.097, rel=1e-14
    )


def test_striker_material_changes_force_spectrum():
    obs = observation("box")
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    ev = [ImpactEvent(0.01, 1.0, energy_j=0.014)]
    contacts = []
    for name in ("vulcanized_rubber", "hardwood"):
        c = compile_two_body_impact_plan(
            material(name),
            material(b.material),
            replace(a, material=name),
            b,
            ev,
            table,
        ).contacts[0]
        fine, _, _ = hc_reference(
            c.velocity_m_s,
            c.pulse_mass_kg,
            c.law.k_hertz,
            c.law.diss_hc,
            16 * SR,
        )
        spec = abs(np.fft.rfft(fine, 16384)) ** 2
        freq = np.fft.rfftfreq(16384, 1 / (16 * SR))
        contacts.append((c.law.tau_c_s, np.average(freq, weights=spec)))
    assert contacts[0][0] / contacts[1][0] > 8
    assert contacts[1][1] / contacts[0][1] > 6


def test_floor_material_sets_contact_response():
    obs = observation("mat")
    a, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    ev = [ImpactEvent(0.01, 1.0, energy_j=0.014)]
    soft, hard = [
        compile_two_body_impact_plan(
            material(a.material),
            material(name),
            a,
            replace(b, material=name),
            ev,
        )
        for name in ("woven_textile_mat", "hardwood")
    ]
    c0, c1 = soft.contacts[0], hard.contacts[0]
    assert c1.law.e_star_pa > 10 * c0.law.e_star_pa
    assert (
        c0.law.tau_c_s > 2 * c1.law.tau_c_s and c1.cutoff_hz > 2 * c0.cutoff_hz
    )
    assert c0.puff_pa_per_n > 0 == c1.puff_pa_per_n


def test_contact_kd_changes_dissipation_not_ring():
    obs = observation("cup", [(0.036, 0.0, 0.145), (0.0, 0.0, 0.0)])
    bank = compile_obs(obs).body_b
    higher_kd = compile_obs(replace(obs, contact_kd=640))
    np.testing.assert_array_equal(higher_kd.body_b.rt60_s, bank.rt60_s)
    assert (
        higher_kd.contacts[0].law.diss_hc
        > compile_obs(obs).contacts[0].law.diss_hc
    )


def test_mount_damping_shortens_shell_ring():
    obs = observation("cup", [(0.036, 0.0, 0.145), (0.0, 0.0, 0.0)])
    bank = compile_obs(obs).body_b
    mounted = compile_obs(replace(obs, mount_damping_ns_m=640.0)).body_b
    rings = np.where(np.asarray(bank.labels) == "shell")[0]
    air = bank.labels.index("air_column")
    assert np.all(mounted.rt60_s[rings] < bank.rt60_s[rings])
    assert mounted.rt60_s[air] <= bank.rt60_s[air] * (1.0 + 1.0e-12)


@pytest.mark.parametrize("zone", [0, 1], ids=["rim", "floor"])
def test_vessel_recoil_and_flexure(renderer, zone):
    from sensetwin.sensors.audio.pbr_engine.render.rigid.enclosure import (
        audit_isolated_impact,
    )

    obs = canary_observations()["cup"]
    strike = replace(obs.events[zone], time_s=0.01)
    plan = compile_obs(replace(obs, events=[strike]))
    (c,) = plan.contacts
    speed, mass = c.velocity_m_s, c.mass_eff_kg
    b = plan.body_b
    modes = b.per_event_pickup_gains[0] ** 2 / b.mass_kg
    striker = plan.body_a
    recoil = striker.per_event_pickup_gains[0] ** 2 / striker.mass_kg
    assert recoil.sum() > 0.
    inverse = 1 / mass + modes.sum() + recoil.sum()
    assert 1 / c.pulse_mass_kg == pytest.approx(inverse)
    a, vessel, _ = renderer._contact_geometry(obs)
    args = material(a.material), material(vessel.material), a, vessel
    bare = compute_two_body_contact_law(*args, speed, mass)
    omega_sq = (2 * math.pi) ** 2 * (b.frequency_hz**2 + bare.tau_c_s**-2)
    flex = np.sum(modes / omega_sq)
    incident = compute_two_body_contact_law(
        *args, speed, mass, local_flex_compliance_m_n=flex
    )
    assert c.law.tau_c_s == pytest.approx(incident.tau_c_s)
    seating = np.ones(SR // 2)
    _, pulse, _ = renderer._prepare_principled_pulses(
        plan, len(seating), seating
    )
    work = audit_isolated_impact(plan, pulse[0], seating)
    impulse = pulse.sum() / SR
    outgoing = 0.5 * mass * (speed - impulse / mass) ** 2
    assert 0 < work < strike.energy_j - outgoing
    # Angular radiation resistance contributes to total damping. A
    # single directional pressure cannot estimate the radiated share.
    loss = np.log(1.0e6) * b.mass_kg / b.rt60_s
    assert np.all(b.radiation_resistance <= loss)
