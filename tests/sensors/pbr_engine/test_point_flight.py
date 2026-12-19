"""Sparse propagation against dense point roots on short receiver spans."""

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.physics import point_flight as flight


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
