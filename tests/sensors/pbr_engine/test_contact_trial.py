"""Physical-time unilateral trials with independent nonlinear references."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.contact_trial import (
    ContactTrial,
)
from sensetwin.sensors.audio.pbr_engine.physics.linear_response import (
    ModalResponse,
    ModalState,
)


def bank():
    return ModalBank(
        frequency_hz=np.array([1/np.pi]),
        rt60_s=np.array([np.log(1000)/.01]),
        mass_kg=np.ones(1),
        radiation_gain=np.ones(1),
        per_event_pickup_gains=np.ones((1, 1)),
        labels=("oscillator",),
        loss_eta=np.ones(1),
    )


def test_multi_contact_and_grazing_knot():
    model = ContactTrial(bank(), [[0]], 5)
    start = ModalResponse(bank()).rest()
    motion = [[i, x, 0] for i, x in enumerate([-1, 0, -1, 2, -1, 2, -1])]
    out = model.solve(start, motion, max_step_s=10, event_s=.001)
    a, b = out.compression_m.T
    widths = np.diff(np.r_[0., out.end_s])
    crossing = a*b < 0
    exact = [2+1/3, 3+2/3, 4+1/3, 5+2/3]
    assert_allclose(out.end_s[crossing], exact, atol=.001)
    assert np.all(widths[crossing] <= .001)
    assert_allclose(out.force_n[:2], 0)
    assert np.all(out.force_n >= 0)
    assert_allclose(out.residual_j, 0, atol=1e-14)


def test_smooth_tangency_moves_away_from_contact():
    model = ContactTrial(bank(), [[1]], 5)
    state = ModalState(0, [-1], [0])
    path = [[0, -1, 0], [.5, -1, 0]]
    out = model.solve(state, path, max_step_s=.5, event_s=1e-6)
    assert out.compression_m[0, 0] == 0
    assert out.compression_m[-1, 1] < 0
    assert_allclose(out.force_n, 0)


def test_no_representable_crossing_bracket():
    model = ContactTrial(bank(), [[0]], 5)
    state = ModalState(1., [0], [0])
    path = [[1., -1, 0], [np.nextafter(1., 2.), 1, 0]]
    with pytest.raises((ValueError, RuntimeError), match="index 1"):
        model.solve(state, path, max_step_s=1, event_s=1e-18)


def test_same_sign_ends_hide_free_modal_crossings():
    model = ContactTrial(bank(), [[1]], .001)
    state = ModalState(0, [1], [0])
    path = [[0, 0, 0], [2*np.pi, 0, 0]]
    out = model.solve(state, path, max_step_s=10, event_s=.0001)
    a, b = out.compression_m.T
    assert np.sum(a*b < 0) == 4
    assert out.port_j.sum() != 0


def test_held_compression_stick_slide_reverse():
    model = ContactTrial(bank(), [[0], [1]], 5, friction=.2)
    state = ModalResponse(bank()).rest()
    path = [[0, 1, 0], [.1, 1, 0], [.2, 1, 1], [.3, 1, 0]]
    out = model.solve(state, path, max_step_s=.1, event_s=.01)
    n, t = out.force_n.T
    assert_allclose(n, 5)
    assert_allclose(t[out.end_s <= .1], 0)
    assert_allclose(t[(out.end_s > .1) & (out.end_s <= .2)], 1)
    assert_allclose(t[out.end_s > .2], -1)
    assert np.min(out.heat_j) >= 0
    assert_allclose(out.residual_j, 0, atol=1e-13)


def test_unresolved_leaves_checkpoint_for_retry():
    model = ContactTrial(bank(), [[1]], 5)
    state = ModalState(0, [1], [0])
    path = [[0, 0, 0], [2*np.pi, 0, 0]]
    with pytest.raises((ValueError, RuntimeError), match="index 1"):
        model.solve(state, path, max_step_s=10, event_s=.001, capacity=1)
    assert_allclose(state.q, 1)
    with pytest.raises(ValueError):
        model.solve(state, path[1:], max_step_s=.1, event_s=.001)


def reference():
    def rhs(t, z):
        q, v, _, _ = z
        f = 5*max(0, -.1 + t - q)**1.5
        return v, f-4*q-.02*v, f, .02*v*v

    result = solve_ivp(
        rhs, (0, 1), [.1, -.2, 0, 0], method="DOP853",
        max_step=.00025, rtol=1e-12, atol=1e-14,
    )
    assert result.success
    return result.y[:, -1]


def test_feedback_convergence_and_port_work():
    model = ContactTrial(bank(), [[1]], 5)
    replay = ModalResponse(bank())
    start = ModalState(0, [.1], [-.2])
    path = [[0, -.1, 0], [1, .9, 0]]
    q, v, work, damping = reference()
    errors = []
    for h in [.04, .002]:
        out = model.solve(start, path, max_step_s=h, event_s=1e-6)
        final = replay.advance(start, out.segments)
        assert_allclose(final.q, out.state.q)
        assert_allclose(final.v, out.state.v)
        delta = [final.q[0]-q, final.v[0]-v, out.drive_j.sum()-work]
        errors.append(np.linalg.norm(delta))
    assert errors[1] < errors[0]/100
    assert errors[1] < 5e-6
    energy = .5*(v*v+4*q*q) - .04
    assert_allclose(out.port_j.sum(), energy+damping, atol=5e-6)
    assert np.abs(out.residual_j).sum() < 1e-12
