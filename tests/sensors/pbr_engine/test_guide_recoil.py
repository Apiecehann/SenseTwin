"""Independent work of the rail canary under piecewise constant force."""

from dataclasses import replace

import numpy as np
import pytest

from fixtures import make_renderer, rail_observation
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)


def _render_pulse(monkeypatch, obs):
    renderer = make_renderer()
    render = renderer._principled_native
    strikes = []

    def capture(plan, n, seating):
        result = render(plan, n, seating)
        (pulse,) = result[3]
        strikes.append((plan, pulse))
        return result

    monkeypatch.setattr(renderer, "_principled_native", capture)
    renderer.render_stream_window(obs)
    (strike,) = strikes
    return strike


def _modal_work(bank, pulse):
    """Integrate each damped oscillator's exact step response from rest."""
    omega = 2 * np.pi * bank.frequency_hz
    gamma = np.log(1000.0) / bank.rt60_s
    pole = np.exp((-gamma + 1j * omega) / SR)
    (pickup,) = bank.per_event_pickup_gains
    stiffness = bank.mass_kg * (omega**2 + gamma**2)
    step = pickup * (1 - pole) * (1 - 1j * gamma / omega) / stiffness
    state = np.zeros_like(pole)
    work = 0.0
    for force in pulse:
        previous = state
        state = pole * previous + step * force
        work += force * (pickup @ (state - previous).real)
    return work


def test_unheld_guide_punch_recoils_against_the_board(monkeypatch):
    obs = rail_observation()
    plan, pulse = _render_pulse(monkeypatch, obs)
    (contact,) = plan.contacts
    assert plan.punch_mass_kg == obs.mass_kg
    assert not contact.load_intervals
    mass, speed = contact.mass_eff_kg, contact.velocity_m_s
    incoming = obs.events[0].energy_j
    assert 0.5 * mass * speed**2 == pytest.approx(incoming, rel=1e-13)
    bodies = plan.body_a, plan.body_b
    mobility = sum(
        (bank.per_event_pickup_gains[0] ** 2 / bank.mass_kg).sum()
        for bank in bodies
    )
    assert 1 / contact.pulse_mass_kg == pytest.approx(
        1 / mass + mobility, rel=1e-13
    )
    impulse = pulse.sum() / SR
    outgoing = 0.5 * mass * (speed - impulse / mass) ** 2
    work = [_modal_work(bank, pulse) for bank in bodies]
    assert min(work) > 0
    assert sum(work) < incoming - outgoing


def test_prescribed_guide_pulse_retains_measured_impulse(monkeypatch):
    obs = rail_observation()
    load = (0.01, 0.001, 15.0)
    contact = ContactRecord.measured(obs.events[0].time_s, load)
    event = replace(obs.events[0], contact=contact)
    plan, pulse = _render_pulse(monkeypatch, replace(obs, events=[event]))
    assert plan.contacts[0].pulse_mass_kg is None
    assert pulse.sum() / SR == pytest.approx(load[0], rel=1e-13)
