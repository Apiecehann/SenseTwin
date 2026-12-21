"""Independent packet, delay-line and shared pickup work checks."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.render import listener, soft_fixture
from sensetwin.sensors.audio.pbr_engine.render.kernels import (
    soft, soft_packets,
)


def test_renewal_waits_for_arrival_and_keeps_unused_tail():
    slopes = [5., 0., -7., 0., 0., 3., 0.]
    packets = soft_packets.crossings(np.arange(1., 8.), np.array(slopes))
    np.testing.assert_allclose(
        packets, [1., 0., -math.sqrt(5.), 0., 0., math.sqrt(15.), 0.])


def test_delay_line_carries_each_prefix_through_a_long_quiet_tail():
    pulse = soft_packets.band_pulse((650., 4800.), SR)
    power = np.array([4., 1., 0., 2., 9., 0., 3.])
    inputs = np.sqrt(power) * np.array([1., -1., 0., -1., 1., 0., -1.])
    full = soft_packets.compact_wave((inputs, pulse))
    for at in range(1, len(inputs) + 1):
        drive = np.pad(inputs[:at], (0, 3 * len(pulse)))
        wave = soft_packets.compact_wave((drive, pulse))
        np.testing.assert_array_equal(wave[:at], full[:at])
        tail = wave[at:] @ wave[at:]
        departed = full[:at] @ full[:at]
        work = power[:at].sum()
        assert departed <= work
        assert departed + tail == pytest.approx(work, rel=1.e-13)
        assert not wave[at + len(pulse):].any()


def test_tiny_opposing_packet_cannot_flip_stored_motion():
    pulse = np.array([1., .75, .5])
    drive = np.array([1., 0., 0., 0., 0.])
    quiet = soft_packets.compact_wave((drive, pulse))
    drive[1] = -1.e-11
    driven = soft_packets.compact_wave((drive, pulse))
    assert np.linalg.norm(driven - quiet) < 3.e-11
    jump, _, _ = soft_fixture._scatter(1., drive[1], ())
    assert abs(jump) < 1.e-20


@pytest.mark.parametrize("opening,rub", [
    (.5, -1.), (-.5, 1.), (3., -.1), (-3., -.1), (0., 1.)])
def test_moving_pickup_signed_work_and_returned_waves(opening, rub):
    strikes = [(.25, .5), (.6, .8)]
    jump, strike, waves = soft_fixture._scatter(opening, rub, strikes)
    midpoint = opening + (jump + strike) / 2
    incoming = sum(a**2 for a, _ in strikes)
    reflected = sum(b**2 for b in waves[1:])
    assert 2 * midpoint * jump == pytest.approx(rub**2 - waves[0]**2)
    assert 2 * midpoint * strike == pytest.approx(incoming - reflected)
    closing = opening + jump + strike
    total = opening**2 + rub**2 + incoming
    assert closing**2 + sum(b**2 for b in waves) == pytest.approx(total)


def test_matched_pickup_and_opposing_arrivals():
    scatter = soft_fixture._scatter
    assert scatter(0., -2., ()) == (-2., 0., (0.,))
    assert scatter(2., 0., ()) == (0., 0., (0.,))
    assert scatter(0., -2., [(2., 1.)]) == (-4., 4., (-2., 2.))
    assert scatter(.5, -1., ())[0] < 0.


def _pickup():
    gain = np.array([-1. + .2j])
    return SimpleNamespace(
        frequency_hz=np.array([1000.]), rt60_s=np.array([.01]),
        mass_kg=np.array([2.]), radiation_gain=gain,
        per_event_pickup_gains=np.ones((1, 1)),
        radiation_source=SimpleNamespace(gain=lambda xyz: 2 * gain))


@pytest.mark.parametrize("spatial", [False, True])
def test_cancelled_velocity_has_no_fixture_sound(monkeypatch, spatial):
    material = resolve_si_material("porcelain")
    count = 512
    obs = SimpleNamespace(
        mass_kg=.1, specimen_dims_m=(.1,) * 3, n_samples=count)
    bank = _pickup()
    wave = np.zeros(count)
    wave[0] = -1.
    monkeypatch.setattr(soft, "_skin", lambda *args: np.zeros(count))
    monkeypatch.setattr(
        soft, "_renewals", lambda *args: wave / math.sqrt(.5 / SR))
    monkeypatch.setattr(
        soft_fixture, "_contacts", lambda *args: {0: [(1., 1.)]})
    mic = SimpleNamespace(moving=False, positions=np.zeros((count, 3)))
    token = listener.active_listener.set(mic if spatial else None)
    try:
        isolated = soft_fixture.fixture_pressure(bank, wave, SR)
        pressure = soft.compliant_rubbing(
            obs, material, np.ones(count), SR, 1, bank, material)
    finally:
        listener.active_listener.reset(token)
    ratio = math.log(1000.) / (.01 * 2 * math.pi * 1000)
    expected = (1 + .4 * ratio) * (2 if spatial else 1)
    assert isolated[0] == pytest.approx(expected)
    np.testing.assert_array_equal(pressure, np.zeros(count))
