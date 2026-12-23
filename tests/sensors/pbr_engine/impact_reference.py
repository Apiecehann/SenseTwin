"""Independent time-domain checks on isolated impulse observations."""

import math
from dataclasses import replace

import pytest

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    C_AIR, RHO_AIR, SR,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.receiver import DELAY


def dipole(renderer, plan, gain, length):
    """Integrate the normalized transit kernel 6u(1-u) over each sample."""
    contact, = plan.contacts
    assert contact.direct_cutoff_hz <= 0
    _, _, derivative = renderer._prepare_principled_pulses(
        plan, length, np.ones(length))
    width = plan.acoustic_transit_s * SR
    edges = np.minimum(np.arange(math.ceil(width) + 1) / width, 1)
    middle = .5 * (edges[1:] + edges[:-1])
    size = np.diff(edges)
    weights = size * (6 * middle * (1 - middle) - size**2 / 2)
    assert abs(sum(weights) - 1) < 1.e-12
    direct = gain * np.convolve(derivative[0], weights)
    start = math.floor(contact.time_s * SR) + DELAY
    pressure = np.zeros(length)
    pressure[start:start + len(direct)] = direct
    return pressure


def response_work(plan, pulse):
    """Evaluate work from force autocorrelation and velocity Green rows."""
    kicks = pulse / SR
    corr = np.correlate(kicks, kicks, "full")[len(kicks) - 1:]
    corr[0] *= .5
    time = np.arange(len(corr)) / SR
    kernel = np.zeros_like(time)
    for bank in (plan.body_a, plan.body_b):
        omega = 2 * np.pi * bank.frequency_hz[:, None]
        decay = np.log(1000.) / bank.rt60_s[:, None]
        mobility = bank.per_event_pickup_gains[0]**2 / bank.mass_kg
        response = np.cos(omega * time) - decay / omega * np.sin(omega * time)
        kernel += mobility @ (np.exp(-decay * time) * response)
    return .5 * kernel[0] * sum(kicks)**2, kernel @ corr


def check_modal_overdraw(renderer, plan):
    from sensetwin.sensors.audio.pbr_engine.physics.contact import (
        _restitution_from_hc_b,
    )
    from sensetwin.sensors.audio.pbr_engine.render.rigid.enclosure import (
        audit_isolated_impact,
    )
    from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
        ModalEnergyError,
    )
    seating = np.ones(SR // 2)
    _, pulses, _ = renderer._prepare_principled_pulses(
        plan, len(seating), seating)
    original = pulses.copy()
    contact, = plan.contacts
    m, v = contact.mass_eff_kg, contact.velocity_m_s
    assert m == pytest.approx(.06075)
    e = _restitution_from_hc_b(contact.law.diss_hc * v)
    impulse = pulses[0].sum() / SR
    mu = contact.pulse_mass_kg
    assert impulse == pytest.approx(mu * v * (1 + e), rel=2.e-6)
    work = audit_isolated_impact(plan, pulses[0], seating)
    outgoing = .5 * m * (v - impulse / m)**2
    loss = .5 * mu * v**2 * (1 - e**2)


    # The instantaneous compression model conserves impulsive energy.
    kicked, distributed = response_work(plan, pulses[0])
    assert work == pytest.approx(distributed, rel=1.e-10)
    assert kicked + outgoing + loss == pytest.approx(.5 * m * v**2,
                                                    rel=.0003)
    # The finite pulse exchanges less work than the ideal kick.
    total = outgoing + work + loss
    assert total <= .5 * m * v**2
    assert 0 < distributed < kicked
    wrong = replace(plan.body_a, per_event_pickup_gains=(
        math.sqrt(m * v**2 / work) * plan.body_a.per_event_pickup_gains))
    with pytest.raises(ModalEnergyError, match="Rigid modal work"):
        audit_isolated_impact(replace(plan, body_a=wrong), pulses[0], seating)
    np.testing.assert_array_equal(pulses, original)


def box_impact(event):
    al, steel = material("aluminum"), material("steel")
    solid = .3**3 - .298**3
    box = BodyGeometrySpec(al, "closed_hollow_box",
                           al.density_kg_m3 * solid, (.3,)*3, .001)
    ball = BodyGeometrySpec(
        steel, "solid_sphere", .1, (.02,)*3, is_static=True)
    plan = compile_two_body_impact_plan(
        al, steel, box, ball, [event], resolved_geometry=True)
    expected = RHO_AIR*3/(8*math.pi*math.sqrt(3)*C_AIR) * solid/box.mass_kg
    return plan, expected
