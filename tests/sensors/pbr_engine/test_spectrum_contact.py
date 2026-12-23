"""Independent spatial and continuous-time checks for spectrum canaries."""
import math

import numpy as np
import pytest
from scipy.signal import firwin

from debt_metrics import metrics
from fixtures import (
    SR, compile_obs, golden_observations, make_renderer, material, observation,
)
from reference_kernel import hc_reference
from sensetwin.sensors.audio.pbr_engine.physics.slide.mode_lateral import (
    elastic_work_share,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.enclosure import (
    audit_isolated_impact,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels.patches import (
    panel_work_share,
)


def test_panel_work_follows_equal_traction():
    wood, steel = material("hardwood"), material("steel")
    assert panel_work_share(wood, wood) == .5
    first = panel_work_share(wood, steel)
    other = panel_work_share(steel, wood)
    assert first + other == pytest.approx(1.)
    assert first > other
    assert first * wood.density_kg_m3 * wood.wave_speed_m_s == pytest.approx(
        other * steel.density_kg_m3 * steel.wave_speed_m_s)


def test_panel_release_accounts_for_sliding_work():
    wood = material("hardwood")
    # Unit stiffness and static extension, one extension of sliding.
    dynamic = wood.mu_dynamic / wood.mu_static
    release = .5 * (1 - dynamic**2)
    work = release + dynamic
    remaining = release * math.exp(-math.pi * wood.loss_factor_eta)
    assert elastic_work_share(wood, wood) * work == pytest.approx(remaining)


@pytest.mark.parametrize("x", [0., .0756])
def test_cell_matches_pressure_moments_and_conserves_work(x):
    obs = observation("box", [(x, 0., 0.)])
    plan = compile_obs(obs)
    c, = plan.contacts
    renderer = make_renderer()
    striker, lid, _ = renderer._contact_geometry(obs)
    radius = 1 / (1 / striker.curvature_m + 1 / lid.curvature_m)
    work = obs.events[0].energy_j
    # W = 8/15 E* a^5 / R² and variance of Hertz traction = a²/5.
    disk = (15 * work * radius**2 / (8 * c.law.e_star_pa))**.2
    nodes, weights = np.polynomial.legendre.leggauss(8)
    axis = nodes * disk * math.sqrt(3 / 5)
    points = [(x + u, v, 0.) for u in axis for v in axis]
    point_bank = compile_body_resonator(
        material(lid.material), lid, strike_points=points)
    mean = np.kron(weights, weights) @ point_bank.per_event_pickup_gains / 4
    row, = plan.body_b.per_event_pickup_gains
    np.testing.assert_allclose(row, mean, atol=1e-10, rtol=1e-10)
    seating = np.ones(SR)
    _, pulse, _ = renderer._prepare_principled_pulses(plan, SR, seating)
    modal = audit_isolated_impact(plan, pulse[0], seating)
    outgoing = c.velocity_m_s - pulse.sum() / (SR * c.mass_eff_kg)
    assert 0 < modal < work - .5 * c.mass_eff_kg * outgoing**2


def _transfer(bank, s):
    # Laplace transform of a velocity kick. Subtract the initial velocity
    # when differentiating to exclude the impulsive acceleration at t=0.
    result = np.zeros_like(s)
    pickup, = bank.per_event_pickup_gains
    for hz, rt, mass, gain, drive in zip(
            bank.frequency_hz, bank.rt60_s, bank.mass_kg,
            bank.radiation_gain, pickup):
        omega = 2 * math.pi * hz
        velocity = s / ((s + math.log(1000) / rt)**2 + omega**2)
        accel = (s * velocity - 1) / omega
        result += drive / mass * (gain.real * velocity + gain.imag * accel)
    return result


def _held_transfer(bank, s, fronts):
    # The rail uses endpoint observations of held force. Difference two
    # analytic step responses to obtain the response to one sample.
    z = np.exp(-s / SR)
    result = np.zeros_like(s)
    pickup, = bank.per_event_pickup_gains
    for hz, rt, mass, gain, drive in zip(
            bank.frequency_hz, bank.rt60_s, bank.mass_kg,
            bank.radiation_gain, pickup):
        omega = 2 * math.pi * hz
        gamma = math.log(1000) / rt
        pole = np.exp((-gamma + 1j * omega) / SR)
        plus = pole / (1 - z * pole)
        minus = pole.conjugate() / (1 - z * pole.conjugate())
        speed = (plus - minus) / (2j * omega)
        accel = .5 * (plus + minus) - gamma * speed
        quad = ((1 - z) * accel - bool(fronts)) / omega
        value = gain.real * (1 - z) * speed + gain.imag * quad
        result += drive / mass * value
    return result


def _bandwidth(n):
    # Force anti-aliasing and sampled Blackman pressure aperture, with
    # linear phase accounted for separately at the time of arrival.
    force = firwin(96 * 16 + 1, .89 / 16, window="blackman")
    lag = np.arange(-48, 49)
    window = np.blackman(97)
    sensor = window * np.sinc(85 * lag / 96) / np.sinc(lag / 96)
    lowpass = abs(np.fft.rfft(force, n * 16))[:n // 2 + 1]
    return lowpass, abs(np.fft.rfft(sensor / sensor.sum(), n))


def _continuous(plan, seating):
    c, = plan.contacts
    # Integrate the unfiltered nonlinear pulse at 768 kHz. Zero padding
    # gives resonances four clip lengths to decay before periodic wrap.
    force, _, _ = hc_reference(
        c.velocity_m_s, c.pulse_mass_kg or c.mass_eff_kg,
        c.law.k_hertz, c.law.diss_hc, 16 * SR)
    n = 4 * len(seating)
    s = 2j * math.pi * np.fft.rfftfreq(n, 1 / SR)
    pulse = np.fft.rfft(force, n * 16)[:len(s)] / 16
    lowpass, sensor = _bandwidth(n)
    response = _transfer(plan.body_a, s) * sensor
    if plan.punch_mass_kg:
        response += _held_transfer(plan.body_b, s, c.panel_fronts)
    else:
        response += _transfer(plan.body_b, s) * sensor
    signal = np.fft.irfft(pulse * lowpass * response)
    # Two 48-sample delays for force decimation and pressure sampling.
    start = int(c.time_s * SR) + 96
    decay = np.cumprod(seating) / np.prod(seating[:start])
    return np.roll(signal, start)[:len(seating)] * decay


@pytest.mark.parametrize("name", [
    "box_center", "box_edge", "guide", "nest", "wood_light", "wood_strong",
])
def test_modal_level_and_spectrum_against_transfer(name, monkeypatch):
    renderer = make_renderer()
    solve = renderer._principled_native
    recorded = []

    def capture(plan, n, seating):
        result = solve(plan, n, seating)
        recorded.append((plan, result[0].copy(), seating))
        return result

    monkeypatch.setattr(renderer, "_principled_native", capture)
    renderer.render_stream_window(golden_observations()[name])
    (plan, modal, seating), = recorded
    predicted = _continuous(plan, seating)
    peak, rms, centre = metrics(predicted)
    got_peak, got_rms, got_centre = metrics(modal)
    # Allow the broadband punch's finite receiver transition band.
    assert got_peak == pytest.approx(peak, rel=.05)
    assert got_rms == pytest.approx(rms, rel=.04)
    assert got_centre == pytest.approx(centre, rel=.08)
