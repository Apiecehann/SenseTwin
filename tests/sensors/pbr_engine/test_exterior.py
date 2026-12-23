"""Independent load and field checks for the fixed exterior."""
import numpy as np
import pytest
from scipy.spatial import ConvexHull, Delaunay

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, C_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.physics.exterior_bem import (
    exterior_bem,
)
from sensetwin.sensors.audio.pbr_engine.physics.exterior_fit import (
    ExteriorState, LossSource,
)


def _disk(n):
    a = np.arange(n) * 2 * np.pi / n
    ring = np.column_stack((np.cos(a), np.sin(a)))
    xy = np.vstack((ring, ring / 2, [[0., 0.]])) * .05
    xyz = np.column_stack((xy, np.zeros(len(xy))))
    return xyz[Delaunay(xy).simplices]


def test_disk_convergence():
    ref = piston([500], .05, [1])
    errors = []
    for count in (8, 16, 32):
        t = _disk(count)
        b = exterior_bem([500], t, np.zeros(len(t), int),
                         [[0, 0, 1]], planar=True)
        errors.append([
            abs((b.force_impedance / ref.force_impedance).item() - 1),
            abs((b.pressure_transfer / ref.pressure_transfer).item() - 1)
        ])
    assert (np.diff(errors, axis=0) < 0).all()
    assert max(errors[-1]) < .01


def _directions(n):
    j = np.arange(n)
    z = 1 - (j + .5) * 2 / n
    r = np.sqrt(1 - z**2)
    a = j * np.pi * (3 - np.sqrt(5))
    return np.column_stack([r * np.cos(a), r * np.sin(a), z])


def _sphere(n):
    v = .05 * _directions(n)
    t = v[ConvexHull(v).simplices]
    bad = np.linalg.det(t) < 0
    t[bad] = t[bad, ::-1]
    return t


def test_breathing_sphere():
    a = .05
    t = _sphere(160)
    b = exterior_bem([500], t, np.zeros(len(t), int), [[0, 0, 1]])
    ik = 2j * np.pi * 500 / C_AIR
    p = AIR_IMPEDANCE * ik * a / (1 + ik * a)
    np.testing.assert_allclose(b.force_impedance, p * 4 * np.pi * a**2,
                               rtol=.025)
    field = p * a * np.exp(-ik * (1 - a))
    np.testing.assert_allclose(b.pressure_transfer, field, rtol=.025)


def _pair(f, wall=False, receivers=((0, 0, 1),)):
    t = np.array([[[5, 0, 0], [7, 0, 0], [5, 2, 0]],
                  [[7, 2, 0], [5, 2, 0], [7, 0, 0]]]) / 100
    return exterior_bem(f, t, [0, 1], receivers,
                        planar=True, rigid_x0=wall)


def test_interference_and_wall_feedback():
    directions = _directions(2048)
    directions[:, 2] = abs(directions[:, 2])
    b = _pair([100], receivers=100 * directions)
    wall = _pair([100], True)
    np.testing.assert_allclose(b.force_impedance,
                               b.force_impedance.transpose(0, 2, 1))
    plus = b.power_w([1, 1])
    minus = b.power_w([1, -1])
    assert 0 < minus < plus * .001
    assert wall.power_w([1, 1]) > 1.9 * plus
    assert abs(wall.pressure_transfer[0, 0, 0]) == pytest.approx(
        2 * abs(_pair([100]).pressure_transfer[0, 0, 0]))
    for speed in ([1, 1], [1, -1]):
        p = b.pressure_transfer @ speed
        flux = np.pi * 100**2 * np.mean(abs(p)**2) / AIR_IMPEDANCE
        np.testing.assert_allclose(b.power_w(speed), flux, rtol=.001)


def test_passive_fit_and_work():
    s = LossSource("lossless", "ideal test baffle", False)
    state = ExteriorState(_pair(np.linspace(100, 1000, 16)), [s, s])
    f = np.arange(130, 1000, 60)
    z = state.impedance(f)
    assert np.linalg.eigvalsh(z.real).min() >= 0
    np.testing.assert_allclose(z, _pair(f).force_impedance, rtol=.02)
    opposite = np.array([1, -1])
    residual = opposite @ z.real @ opposite
    assert np.all(residual < .01 * z.real.sum(axis=(1, 2)))
    dt = 1 / 48000
    work = 0
    for v in np.random.default_rng(1).normal(size=(100, 2)):
        offset, jac = state.reaction(dt)
        load = state.advance(v, dt) * state.area_m2
        np.testing.assert_allclose(offset + jac @ v, load)
        work += dt * (load @ v)
    assert 0 < state.stored_j < work
    assert work == pytest.approx(state.stored_j + state.radiated_j)
    with pytest.raises(ValueError, match="steps"):
        state.advance([0, 0], .01)
    with pytest.raises(ValueError, match="outside"):
        state.impedance([2000])


@pytest.mark.parametrize("source", [
    LossSource("structural", "", False),
    LossSource("lossless", "other load", True),
    LossSource("combined", "ringdown", False),
])
def test_loss_evidence(source):
    with pytest.raises(ValueError):
        ExteriorState(piston([100, 200, 300, 400], .05, [1]), [source])


def test_invalid_geometry_and_band():
    t = _sphere(16)
    ports = np.zeros(len(t), int)
    with pytest.raises(ValueError, match="outward"):
        exterior_bem([100], t[:, ::-1], ports, [[0, 0, 1]])
    with pytest.raises(ValueError, match="open"):
        exterior_bem([100], t[1:], ports[1:], [[0, 0, 1]])
    with pytest.raises(ValueError, match="wavelength"):
        _pair([16000])
    with pytest.raises(ValueError, match="positive"):
        piston([-1], .05, [1])


def test_ultrasonic_piston_phase():
    values = piston([21000], .05, [1])
    k = 2 * np.pi * 21000 / C_AIR
    edge = np.exp(-1j * k * np.hypot(1, .05))
    expected = AIR_IMPEDANCE * (np.exp(-1j * k) - edge)
    assert values.pressure_transfer.item() == pytest.approx(expected)
    assert values.power_w([1]).item() > 0
