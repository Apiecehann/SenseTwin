"""Measure causal transfer, aperture work and passive pressure queries."""
import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    C_AIR as C, AIR_IMPEDANCE as Z,
)
from sensetwin.sensors.audio.pbr_engine.physics.shared_air import (
    AirGrid, SharedAir, Wall,
)


def _axes(n):
    return np.linspace(0, 1, n + 1), [0, 1], [0, 1]


def _pulse(t):
    return np.sin(np.pi * np.clip(t / .94, 0, 1))**4


def _tube(n):
    walls = Wall(0, 0, 1, port=0), Wall(0, n, -1, port=1)
    return SharedAir(AirGrid(_axes(n), walls))


def _signal(t):
    return [_pulse(t * C) / Z, 0.]


def test_self_load_plus_distinct_echoes():
    n = 96
    air = _tube(n)
    state = air.initial()
    dt = .46 / (n * C)
    pressures = []
    for _ in range(int(5 / (C * dt))):
        step = air.step(state, dt, _signal)
        state = step.state
        pressures.append(step.pressure_pa)
    p, q = np.array(pressures).T
    x = (np.arange(len(p)) + .5) * (C * dt)
    exact = _pulse(x) + 2 * (_pulse(x - 2) + _pulse(x - 4))
    np.testing.assert_allclose(p, exact, atol=.065)
    np.testing.assert_allclose(q, 2 * (_pulse(x - 1) + _pulse(x - 3)),
                               atol=.05)
    assert abs(x[p.argmax()] - 2.47) < .012
    assert p.max() == pytest.approx(2, rel=.004)
    later = []
    for _ in range(int(2 / (C * dt))):
        step = air.step(state, dt, [0, 0])
        state = step.state
        later.append((state.time_s * C, step.pressure_pa[0]))
    time, third = np.array(later).T
    assert abs(time[third.argmax()] - 6.47) < .024
    assert third.max() == pytest.approx(2., rel=.01)


def test_receiver_and_reflector_doppler():
    n, mach = 88, .08
    x, y, z = _axes(n)
    grid = AirGrid((x, y, z), [Wall(0, n, -1, port=0)], [Wall(0, 0, 1)])
    air = SharedAir(grid)
    base = Z * C * mach

    def field(x, y, z):
        p = _pulse(x)
        return np.stack((p - base, p + base, 0 * y, 0 * z), axis=-1)

    state = air.initial(field)
    dt = .42 / (C * n)
    output = []
    for i in range(int(2.3 / (dt * C))):
        t = (i + 1) * dt * C
        end = (x * (1 + mach * t), y, z)
        step = air.step(state, dt, [0], end)
        state = step.state
        rx = .12 + .04 * t
        p = air.directional(state, [rx, .5, .5], [1, 0, 0], .5)
        incoming = 1 + (mach - 1) * (t + rx - 1) / (1 + mach)
        output.append((p + base, _pulse(incoming)))
        assert abs(step.residual_j) < 1e-10
        assert step.motion_j == pytest.approx(step.work_j)
    observed, exact = np.array(output).T
    np.testing.assert_allclose(observed, exact, atol=.017)
    assert abs(observed.argmax() - exact.argmax()) <= 2


def _aperture(upper):
    span = slice(0, upper), slice(None)
    walls = [Wall(0, 0, 1, port=0), Wall(0, 2, 1, span),
             Wall(0, 4, -1, port=1)]
    axes = (np.linspace(0, 1, 5), [0, .4, 1], [0, .8])
    return SharedAir(AirGrid(axes, walls))


def _transfer(air, index):
    state = air.initial()
    output = []
    for _ in range(32):
        speed = np.eye(2)[index] / Z
        step = air.step(state, .05 / C, speed)
        state = step.state
        output.append(step.force_n[1 - index])
    return np.array(output)


def test_aperture_reciprocity_and_sealed_partition():
    a = _transfer(_aperture(1), 0)
    b = _transfer(_aperture(1), 1)
    assert max(abs(a)) > .1
    np.testing.assert_allclose(a, b, atol=1e-14)
    assert not _transfer(_aperture(2), 0).any()


def test_inflight_continuation_and_observation_independence():
    air = _tube(4)
    initial = air.initial()
    state = air.step(initial, 1e-4, [.02, 0]).state
    saved = state.field.copy()
    first = air.step(state, 1e-4, [0, 0])
    air.observe(state, [[.03, .01, .1], [.4, .3, .2]])
    replay = air.step(state, 1e-4, [0, 0])
    np.testing.assert_array_equal(saved, state.field)
    np.testing.assert_array_equal(first.state.field, replay.state.field)
    np.testing.assert_array_equal(first.pressure_pa, replay.pressure_pa)
    assert first.state.energy_j < state.energy_j
    assert not state.field.flags.writeable


def test_opposing_pistons_cancel_at_center():
    air = _tube(5)
    state = air.initial()
    for _ in range(24):
        state = air.step(state, .04 / C, [1 / Z, -1 / Z]).state
    p, u = air.observe(state, [.5, .5, .5])
    assert abs(p) < 1e-14
    assert Z * u[0] > 1.5


def test_pressure_integrates_to_traction_and_signed_work():
    axes = [0, .4], [0, 1, 3], [0, 2]
    ids = np.arange(8).reshape(4, 2)
    air = SharedAir(AirGrid(axes, [Wall(0, 0, 1, port=ids)]))
    state = air.initial()
    ports, xyz, area, axis, side = next(air.quadrature(state))
    assert (axis, side) == (0, 1)
    assert area.sum() == pytest.approx(6)
    np.testing.assert_array_equal(ports, np.arange(8))
    speed = xyz[:, 1] - xyz[:, 2]
    dt = 1e-5
    result = air.step(state, dt, speed)
    expected = -result.pressure_pa * area
    np.testing.assert_allclose(expected, result.force_n)
    assert result.work_j == pytest.approx(-dt * expected @ speed)
    np.testing.assert_allclose(result.port_work_j, -dt * expected * speed)


def test_outgoing_pulse_balance():
    air = SharedAir(AirGrid(_axes(20), openings=[Wall(0, 20, -1)]))

    def field(x, y, z):
        return np.stack((_pulse(x), _pulse(x), 0 * y, 0 * z), axis=-1)

    state = air.initial(field)
    initial = state.energy_j
    radiated = loss = 0.
    for _ in range(120):
        r = air.step(state, .012 / C, [])
        assert r.work_j == 0
        assert r.radiated_j >= 0 and r.dissipated_j >= 0
        state = r.state
        radiated += r.radiated_j
        loss += r.dissipated_j
    assert radiated > .95 * initial
    assert state.energy_j < 1e-5 * initial
    total = state.energy_j + radiated + loss
    assert total == pytest.approx(initial, rel=1e-5, abs=0)


def test_geometry_and_duplicate_fail_before_advance():
    w = Wall(0, 2, -1)
    with pytest.raises(ValueError, match="duplicate"):
        SharedAir(AirGrid(_axes(2), [w, w]))
    air = _tube(2)
    state = air.initial()
    with pytest.raises(ValueError, match="supersonic"):
        air.step(state, 1e-6, [0, 0], ([0, .55, 1], [0, 1], [0, 1]))
    with pytest.raises(ValueError, match="topology"):
        air.step(state, 1e-6, [0, 0], _axes(3))
    with pytest.raises(ValueError, match="crossed"):
        air.step(state, 1e-6, [0, 0], ([0, 1, .2], [0, 1], [0, 1]))
    assert state.energy_j == 0


def _source_echo(n):
    """Radial Gaussian regularization of a stationary point impulse."""
    width = .63
    x = np.linspace(-2, 1, 3 * n + 1)
    y = np.linspace(0, 2, 2 * n + 1)
    air = SharedAir(AirGrid((x, y, y)))

    def gaussian(r2):
        return np.exp(-r2 / width**2)

    def impulse(x, y, z):
        r2 = y**2 + z**2
        p = gaussian(x**2 + r2) + gaussian((2 - x)**2 + r2)
        return np.stack((p, 0 * x, 0 * y, 0 * z), axis=-1)

    state = air.initial(impulse)
    out = []
    for _ in range(16 * n):
        state = air.step(state, .16 / (n * C), []).state
        out.append(air.observe(state, [0, 0, 0])[0])
    t = np.arange(1, len(out) + 1) * (.16 / n)
    direct = (1 - 2 * (t / width)**2) * gaussian(t**2)
    early = (2 - t) * gaussian((2 - t)**2)
    late = (2 + t) * gaussian((2 + t)**2)
    return t, out - direct, (early + late) / 4


def test_spherical_self_return_against_rigid_plane_image():
    t, coarse, image = _source_echo(4)
    fine = _source_echo(8)[1][1::2]
    echo = t > 1.35
    error = abs(fine - image)[echo]
    assert error.max() < .4 * abs(coarse - image)[echo].max()
    assert abs(fine[echo].max() - image[echo].max()) < .004
    # The image waveform crosses zero at the round-trip time.
    extrapolated = fine + (fine - coarse) / 3
    crossing = t[echo][abs(extrapolated[echo]).argmin()]
    assert crossing == pytest.approx(2.)
    assert abs(extrapolated - image)[echo].max() < .016
