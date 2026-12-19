"""Sparse propagation against dense point roots on short receiver spans."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.physics import point_flight as flight
from sensetwin.sensors.audio.pbr_engine.render import point_motion


def _packet(speed):
    count = 8
    times = np.arange(count + 1) / SR
    pose = np.zeros((count + 1, 7))
    pose[:, 2] = times * speed
    pose[:, 6] = 1.
    points = np.zeros((4, 3))
    points[:, 2] = -np.array([1., 9., 12.5, 30.]) * C_AIR / SR
    nodes = flight._Nodes(points, np.ones((1, len(points))), pose)
    omega = np.array([3200.])
    motion = np.exp(-1j * omega[:, None] * times[:-1])
    return flight.Emission(0, motion, omega, np.zeros(1), (nodes,))


@pytest.mark.parametrize("speed", [0., 27., -35.])
@pytest.mark.parametrize("start", [0, 8, 16, 30, 38, 60])
def test_pressure_and_continuation(speed, start):
    packet = _packet(speed)
    nodes, = packet.surfaces
    receivers = np.zeros((9, 3))
    receivers[:, 2] = np.arange(9) * speed / SR
    times = (np.arange(9) + start) / SR
    distance, samples = flight._roots(nodes.points, nodes.pose,
                                      times, receivers)
    out = np.zeros(8)
    pending = flight.receive(packet, start, receivers, out)
    assert pending == np.any(samples[:, -1] < 8)
    valid = (samples >= 0) & (samples < 8)
    pressure = np.cos(packet.omega * samples / SR) / distance
    expected = np.where(valid, pressure, 0.).sum(axis=0)
    np.testing.assert_allclose(out, expected[:-1], atol=1e-12)


def test_slow_convergence_uses_dense_solver(monkeypatch):
    packet = _packet(.8 * C_AIR)
    receivers = np.zeros((9, 3))
    receivers[:, 2] = 6 * C_AIR / SR
    called = []
    dense = flight._roots

    def record(*args):
        called.append(True)
        return dense(*args)

    monkeypatch.setattr(flight, "_roots", record)
    out = np.zeros(8)
    flight.receive(packet, 0, receivers, out)
    assert called
    assert np.any(out)


@pytest.mark.parametrize("size", [1, 128])
@pytest.mark.parametrize("start", [8, 12, 15, 16, 23])
@pytest.mark.parametrize("ratio, delay", [
    (-.8, 8.6), (-.875, 8.), (.8, 8.4), (-.99, 8.), (.99, 8.96),
])
def test_late_reception_against_linear_motion(start, ratio, delay, size):
    packet = _packet(ratio * C_AIR)
    nodes, = packet.surfaces
    point = np.array([[0., 0., -delay * C_AIR / SR]])
    nodes = flight._Nodes(np.tile(point, (size, 1)),
                          np.full((1, size), 1 / size), nodes.pose)
    packet = replace(packet, surfaces=(nodes,))
    receivers = np.zeros((9, 3))
    receive = start + np.arange(9)
    # In sample units, reception = emission + delay - ratio * emission.
    interior = (receive - delay) / (1 - ratio)
    travel = delay - ratio * np.clip(interior, 0, 8)
    expected = receive - travel
    distance, samples = flight._roots(point, nodes.pose, receive / SR,
                                      receivers)
    np.testing.assert_allclose(samples[0], expected, atol=1e-9, rtol=0)
    np.testing.assert_allclose(distance[0], travel * C_AIR / SR, rtol=1e-10)
    out = np.zeros(8)
    pending = flight.receive(packet, start, receivers, out)
    valid = (receive >= delay) & (receive < delay + 8 * (1 - ratio))
    pressure = np.cos(packet.omega * expected / SR) / (travel * C_AIR / SR)
    np.testing.assert_allclose(out, np.where(valid, pressure, 0.)[:-1],
                               atol=1e-10, rtol=1e-10)
    assert pending == (receive[-1] < delay + 8 * (1 - ratio))


def _large(speed):
    packet = _packet(speed)
    nodes, = packet.surfaces
    points = np.tile(nodes.points, (32, 1))
    gains = np.linspace(-.01, .03, len(points))[None, :]
    surface = flight._Nodes(points, gains, nodes.pose)
    return replace(packet, surfaces=(surface,), gamma=np.array([5.]))


@pytest.mark.parametrize("speed", [0., 27., -.8 * C_AIR])
def test_packet_workers_match_serial_solver(monkeypatch, speed):
    packet = _large(speed)
    positions = np.zeros((9, 3))
    positions[:, 2] = np.arange(9) * 11. / SR
    packets = tuple(replace(packet, start=i) for i in range(9))
    args = ({(0, "mic"): ()}, packets, 8, {"mic": positions})
    pressure, pending = point_motion._arrivals(*args)
    monkeypatch.setattr(flight, "_accelerated", lambda p: False)
    reference = np.zeros(8)
    kept = tuple(p.start for p in packets
                 if flight.receive(p, 8, positions, reference))
    assert tuple(p.start for p in pending[0, "mic"]) == kept
    np.testing.assert_allclose(pressure[0, "mic"], reference,
                               atol=1e-12, rtol=1e-11)


def test_critical_damping_uses_general_velocity():
    packet = _large(0.)
    assert flight._accelerated(packet)
    assert not flight._accelerated(replace(packet, gamma=packet.omega))


def test_unresolved_roots_publish_no_partial_pressure(monkeypatch):
    packet = _large(-.8 * C_AIR)
    positions = np.zeros((9, 3))
    positions[:, 2] = np.arange(9) * 11. / SR
    out = np.zeros(8)

    def unresolved(*args):
        raise ValueError("unresolved root")

    monkeypatch.setattr(flight, "_roots", unresolved)
    with pytest.raises(ValueError, match="unresolved root"):
        flight.receive(packet, 8, positions, out)
    assert not np.any(out)


@pytest.mark.parametrize("start", [0, 8, 16, 30, 38, 60])
@pytest.mark.parametrize("speed", [0., .05])
def test_accelerated_arrivals_against_analytic_motion(speed, start):
    packet = replace(_large(speed), gamma=np.zeros(1))
    nodes, = packet.surfaces
    receivers = np.zeros((9, 3))
    out = np.zeros(8)
    pending = flight.receive(packet, start, receivers, out)
    delay = -nodes.points[:, 2, None] * SR / C_AIR
    emitted = (start + np.arange(9) - delay) / (1 - speed / C_AIR)
    distance = (delay * C_AIR - speed * emitted) / SR
    wave = np.cos(packet.omega * emitted / SR) / distance
    valid = (emitted >= 0) & (emitted < 8)
    expected = nodes.gains @ np.where(valid, wave, 0.)
    np.testing.assert_allclose(out, expected[0, :-1], atol=1e-11)
    assert pending == np.any(emitted[:, -1] < 8)


@pytest.mark.parametrize("silent", [True, False])
def test_rotating_packet_matches_reference(monkeypatch, silent):
    packet = _large(.03)
    nodes, = packet.surfaces
    angle = np.arange(9) * .0001
    nodes.pose[:, 3] = np.sin(angle)
    nodes.pose[:, 6] = np.cos(angle)
    packet = replace(packet, motion=packet.motion * (not silent))
    positions = np.zeros((9, 3))
    positions[:, 1] = .012
    out = np.zeros(8)
    pending = flight.receive(packet, 8, positions, out)
    monkeypatch.setattr(flight, "_accelerated", lambda p: False)
    expected = np.zeros(8)
    assert pending == flight.receive(packet, 8, positions, expected)
    np.testing.assert_allclose(out, expected, atol=1e-12, rtol=1e-11)


def test_silent_history_still_checks_distance():
    packet = _large(0.)
    packet = replace(packet, motion=np.zeros_like(packet.motion))
    positions = np.tile(packet.surfaces[0].points[0], (9, 1))
    with pytest.raises(ValueError, match="nonzero microphone distance"):
        flight.receive(packet, 0, positions, np.zeros(8))


@pytest.mark.parametrize("speed", [0., .03])
def test_zero_gains_preserve_pressure_bytes_and_pending(speed):
    packet = _large(speed)
    nodes, = packet.surfaces
    gains = np.vstack((np.zeros_like(nodes.gains), nodes.gains))
    sparse = replace(packet, surfaces=(replace(nodes, gains=gains),),
                     motion=np.tile(packet.motion, (2, 1)),
                     omega=np.tile(packet.omega, 2),
                     gamma=np.tile(packet.gamma, 2))
    receivers = np.zeros((9, 3))
    receivers[:, 1] = np.arange(9) * .0001
    expected = np.zeros(8)
    actual = np.zeros(8)
    pending = flight.receive(packet, 8, receivers, expected)
    assert flight.receive(sparse, 8, receivers, actual) == pending
    assert actual.tobytes() == expected.tobytes()
