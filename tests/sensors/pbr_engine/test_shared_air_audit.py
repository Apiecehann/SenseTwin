"""Stationary and moving air energy and refinement acceptance."""
import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR as C
from sensetwin.sensors.audio.pbr_engine.physics.cavity_fem import (
    TrianglePatch, tetra_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.shared_air import (
    AirGrid, SharedAir, Wall,
)
from sensetwin.sensors.audio.pbr_engine.physics.shared_air_audit import (
    Accuracy, AirFailure, Trial, verify,
)


def _grid(level):
    return AirGrid((np.linspace(0, 1, 2**level + 1), [0, 1], [0, 1]))


def _field(x, y, z):
    return np.stack((np.cos(np.pi * x), 0 * x, 0 * y, 0 * z), axis=-1)


def test_standing_wave_refines_space_and_time():
    trial = Trial(_grid, [], .25 / C, field=_field)
    r = verify(trial, Accuracy(.01, .02, .01, 1e-6, 64, 128))
    assert r.history[0].time > 1
    assert r.history[-1].level > 0
    assert r.history[-1].space <= 1
    receiver = [.25, .5, .5]
    p, _ = r.domain.observe(r.state, receiver)
    assert abs(p - .5) < .003
    assert r.state.time_s == pytest.approx(trial.duration_s)


def test_failed_interval_identifies_budget_and_criterion():
    trial = Trial(_grid, [], .25 / C, field=_field)
    limits = Accuracy(.001, .0001, .0001, 1e-12, 4, 128)
    with pytest.raises(AirFailure, match="mesh budget") as error:
        verify(trial, limits)
    assert error.value.interval == (0., trial.duration_s)
    assert error.value.history[-1].space > 1
    with pytest.raises(AirFailure, match="time budget"):
        verify(trial, Accuracy(.01, .02, .01, 1e-6, 64, 2))


def test_mechanical_pressure_feedback_preserves_interface_power():
    grid = AirGrid(_grid(2).axes, [Wall(0, 0, 1, port=0),
                                  Wall(0, 4, -1, port=1)])
    air = SharedAir(grid)
    state = air.initial(_field)
    trace = np.array([[1., .5], [-1., 2.]])
    dt = 1e-5
    mass = np.diag([1., 2.])
    speed = np.array([.3, .1])
    offset, matrix = air.reaction(state, dt, trace)
    lhs = mass - dt / 2 * matrix
    middle = np.linalg.solve(lhs, mass @ speed + dt / 2 * offset)
    new = 2 * middle - speed
    r = air.step(state, dt, trace @ middle)
    load = trace.T @ r.force_n
    np.testing.assert_allclose(load, offset + matrix @ middle)
    work = (new @ mass @ new - speed @ mass @ speed) / 2
    assert work == pytest.approx(-r.work_j, rel=1e-12)
    energy = r.state.energy_j - state.energy_j + work + r.dissipated_j
    assert abs(energy) < .00001 * abs(work)


def test_motion_and_elastic_speed_are_counted_once():
    air = SharedAir(AirGrid(_grid(2).axes, [Wall(0, 0, 1, port=0)]))
    s = air.initial()
    axes = s.axes
    dt = 1e-5
    x = axes[0] + (1 - axes[0]) * dt
    moving = (x, *axes[1:])
    still = air.step(s, dt, [-1.], moving)
    assert still.state.energy_j == 0
    r = air.step(s, dt, [.5], moving)
    assert r.work_j == pytest.approx(1.5 * r.motion_j)
    assert r.port_motion_j.item() == pytest.approx(r.motion_j)
    assert r.port_work_j.item() == pytest.approx(r.work_j)
    assert r.swept_j < 0


def test_unwindowed_cavity_retains_full_discrete_basis():
    xyz = np.vstack((np.zeros(3), np.eye(3))) * .001
    patch = TrianglePatch("wall", [[0, 1, 2]])
    result = tetra_modes(xyz, [[0, 1, 2, 3]], None, [patch])
    assert len(result.omega) == len(xyz)
    assert result.omega[-1] / (2 * np.pi) > 20000
