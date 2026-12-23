"""Independent analytic and work checks for timed native modal trials."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.linear_response import (
    ModalResponse,
    ModalState,
    weighted_return,
)


def _bank(omega=(3., 5., 8.), gamma=(0.1, 5., 12.)):
    n = len(omega)
    return ModalBank(
        frequency_hz=np.asarray(omega)/(2*np.pi),
        rt60_s=np.log(1000)/np.asarray(gamma),
        mass_kg=np.arange(2., 2.+n),
        radiation_gain=np.full(n, 1.-2.j),
        per_event_pickup_gains=np.ones((1, n)),
        labels=tuple(map(str, range(n))),
        loss_eta=np.ones(n),
    )


@pytest.mark.parametrize("force", [0., -1.75])
def test_all_damping_regimes(force):
    bank = _bank()
    trial = ModalResponse(bank)
    state = ModalState(-0.1, [1., 2., 3.], [-1., 0., 1.])
    sample = trial.at(state, 0.23, [force])
    for i, (w, g) in enumerate([(3., 0.1), (5., 5.), (8., 12.)]):
        u = force/bank.mass_kg[i]
        a = np.array([[0, 1, 0], [-w*w, -2*g, u], [0, 0, 0]])
        y = expm(0.33*a) @ [state.q[i], state.v[i], 1.]
        actual = sample.state.q[i], sample.state.v[i]
        assert_allclose(actual, y[:2], rtol=1e-13, atol=1e-14)
        assert_allclose(sample.acceleration[i], a[1] @ y, atol=1e-13)


def test_long_tail_after_known_drive():
    w, g = 1379., 0.002
    trial = ModalResponse(_bank([w], [g]))
    start = trial.rest()
    width = 0.00083
    end = 5.137
    state = trial.advance(start, [(width, [2.]), (end, None)])
    d = np.sqrt(w*w-g*g)

    def step_v(t):
        return np.exp(-g*t)*np.sin(d*t)/d

    expected = step_v(end) - step_v(end-width)
    assert abs(expected) > 1.e-5
    assert_allclose(state.v, [expected], rtol=1.e-10)
    assert_allclose(trial.at(start, end).state.v, [0.])


def test_arbitrary_partition_and_checkpoint_replay():
    model = ModalResponse(_bank())
    start = model.rest()
    original = [(0.51, [1.]), (0.7, [-0.5]), (1., None)]
    expected = model.advance(start, original)
    checkpoint = model.at(start, 0.013, [1.]).state
    segments = [
        (0.3, [1.]), (0.51, [1.]), (0.513, [-0.5]),
        (0.7, [-0.5]), (0.701, None), (1., None),
    ]
    replay = model.advance(checkpoint, segments)
    assert_allclose(replay.q, expected.q, atol=2.e-16)
    assert_allclose(replay.v, expected.v, atol=2.e-16)
    with pytest.raises(ValueError):
        model.advance(checkpoint, [(0.25, None), (0.24, None)])
    assert np.array_equal(model.advance(checkpoint, segments).v, replay.v)
    with pytest.raises(ValueError):
        checkpoint.v[0] = -1.


def test_conjugate_ports_and_force_jump():
    trace = np.array([[1., 2., 3.], [-1., 0., 1.]])
    model = ModalResponse(_bank(), trace)
    load = np.array([2., -3.])
    left = model.at(model.rest(), 0.1, load)
    right = model.at(left.state, 0.1)
    assert_allclose(left.port_q, trace @ left.state.q)
    assert_allclose(load @ left.port_v, left.generalized_force @ left.state.v)
    assert_allclose(left.port_v, right.port_v)
    da = (trace.T @ load)/[2., 3., 4.]
    assert_allclose(left.acceleration - right.acceleration, da)
    dp = -2.*sum(da/[3., 5., 8.])
    assert_allclose(left.pressure_pa - right.pressure_pa, dp)
    assert 0 < left.energy_j < load @ left.port_q


def test_clock_work():
    b = np.array([[1., 0.], [0.3, 0.7], [0., 1.]])
    w, local = np.array([0.03, 0.07]), np.array([0.01, 0.04, 0.05])
    r = weighted_return(b, w, local)
    force, v = np.array([8., -1.]), np.array([4., 7., -9.])
    assert_allclose((force*w) @ (r @ v), ((b @ force)*local) @ v)
    with pytest.raises(ValueError):
        weighted_return(b, [0., 0.1], local)


@pytest.mark.parametrize("ports", [0, 2])
def test_silent_bank(ports):
    model = ModalResponse(_bank([], []), np.empty((ports, 0)))
    sample = model.at(model.rest(), 1., np.ones(ports))
    assert_allclose(sample.port_v, np.zeros(ports))
    assert sample.energy_j == sample.pressure_pa == 0.
