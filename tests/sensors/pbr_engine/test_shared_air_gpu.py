"""CUDA parity over the same moving and stationary acoustic trials."""
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.shared_air import (
    AirCFL, AirGrid, SharedAir, Wall,
)
from sensetwin.sensors.audio.pbr_engine.physics.shared_air_audit import (
    Accuracy, _field_error,
)


@pytest.fixture
def device():
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return "cuda:0"


def _grid():
    axes = ([0, .2, .6, .9, 1], [0, .2, 1], [0, .5, .7, 1])
    aperture = Wall(0, 2, 1, (slice(0, 1), slice(None)))
    walls = (Wall(0, 0, 1, port=0), Wall(0, 4, -1, port=1),
             Wall(1, 2, -1, port=2), aperture)
    return AirGrid(axes, walls, [Wall(2, 0, 1)])


def _field(x, y, z):
    return np.stack((x - y, z + x, y * z, x + z), axis=-1)


def _drive(t):
    return [.01 * np.cos(3000 * t), -.02, .03 * np.sin(700 * t)]


def _same_step(expected, actual):
    for name, value in vars(expected).items():
        if name != "state":
            np.testing.assert_allclose(getattr(actual, name), value,
                                       rtol=1e-11, atol=2e-15,
                                       err_msg=name)
    a, b = expected.state, actual.state
    np.testing.assert_allclose(b.field.numpy(), a.field, rtol=1e-12,
                               atol=1e-12)
    assert b.energy_j == pytest.approx(a.energy_j, rel=1e-12)
    assert b.time_s == a.time_s


@pytest.mark.parametrize("moving", [False, True])
def test_aperture_and_work(device, moving):
    grid = _grid()
    cpu, gpu = SharedAir(grid), SharedAir(grid, device=device)
    a, b = cpu.initial(_field), gpu.initial(_field)
    dt = 2e-5
    x, y, z = grid.axes
    for step in range(24):
        t = dt * min(step + 1, 23 - step)
        axes = (x + t, y * (1 - t), z * (1 + t)) if moving else None
        left = cpu.step(a, dt, _drive, axes)
        right = gpu.step(b, dt, _drive, axes)
        _same_step(left, right)
        a, b = left.state, right.state
    limits = Accuracy(1e-10, 1e-10, 1e-10, 1e-10, 24, 24)
    assert _field_error(a, b, limits) < 1
    _check_observation(cpu, a, gpu, b)


def _check_observation(cpu, a, gpu, b):
    xyz = [[.46, .7, .3], [.6, .2, .5]]
    for u, v in zip(cpu.observe(a, xyz), gpu.observe(b, xyz)):
        np.testing.assert_allclose(u, v, atol=1e-12)


def test_reversal_replay_and_sheet_exchange(device):
    air = SharedAir(_grid(), device=device)
    state = air.initial()
    speed = np.array([.1, -.1, 0])
    plus = air.step(state, 1e-5, speed)
    air.observe(plus.state, [.2, .6, .5])
    minus = air.step(state, 1e-5, -speed)
    np.testing.assert_allclose(plus.force_n, -minus.force_n)
    np.testing.assert_allclose(plus.port_work_j, minus.port_work_j)
    assert plus.work_j > 0
    with pytest.raises(AirCFL):
        air.step(state, 1, speed)
    _same_step(air.step(state, 1e-5, speed), plus)
    assert not state.field.numpy().any()
    ids = np.array([2, 12, 16])
    delta = np.arange(9.).reshape(3, 3)
    field = plus.state.field
    before = field.gather(ids)
    pushed = field.add_velocity(ids, delta)
    np.testing.assert_array_equal(field.gather(ids), before)
    np.testing.assert_allclose(pushed.gather(ids)[:, 1:],
                               before[:, 1:] + delta)
    host = replace(plus.state, field=pushed.numpy())
    assert pushed.energy_j == pytest.approx(host.energy_j, rel=1e-12)


def test_nodal_drive_and_rollback(device):
    ids = np.array([[1, 0], [1, 2]])
    axes = ([0, 1],) * 3
    grid = AirGrid(axes, [Wall(0, 1, -1, port=ids), Wall(1, 0, 1, port=0)])
    cpu, gpu = SharedAir(grid), SharedAir(grid, device=device)
    host, state = cpu.initial(), gpu.initial()
    expected = cpu.step(host, 1e-5, _drive)
    first = gpu.step(state, 1e-5, _drive)
    _same_step(expected, first)
    replay = gpu.step(state, 1e-5, _drive)
    np.testing.assert_array_equal(first.force_n, replay.force_n)
    assert first.state.energy_j == replay.state.energy_j
    with pytest.raises(ValueError, match="CUDA state"):
        gpu.step(host, 1e-5, _drive)


def test_reject_unknown_backend():
    with pytest.raises(ValueError, match="CUDA"):
        SharedAir(_grid(), device="other")


@pytest.mark.parametrize("count", [3, 5])
def test_refinement_error(device, count):
    limits = Accuracy(.001, 1e-5, .01, 1e-6, 64, 128)

    def state(n, target):
        grid = AirGrid((np.linspace(0, 1, n), [0, .5, 1], [0, 1]))
        air = SharedAir(grid, device=target)
        return air.step(air.initial(_field), 1e-5 * n, []).state

    def compare(target):
        a = state(3, target)
        b = state(count, target)
        return _field_error(a, b, limits)

    assert compare(device) == pytest.approx(compare("cpu"), rel=1e-12)
