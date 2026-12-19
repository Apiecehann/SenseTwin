"""Causal bounded force reconstruction at a completed substep."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.point_binding import Column
from sensetwin.sensors.audio.pbr_engine.physics.admissible_solve import (
    Family, solve,
)
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, Infeasible, Modal, State, Work, advance,
)
from sensetwin.sensors.audio.pbr_engine.render.shared_work import (
    BankInput, Drive, Measurement,
)
from test_prefix_balance import A, EMPTY, LEFT, bind, point, trial
from test_shared_bridge import run, native_lib
from test_shared_work import MODES, MOVING, RADIATION, SR

FIRST = (1., .5, 1.5, 1.)
SECOND = (1., 1.5, .5, 1.)
MODEL = Family(FIRST, SECOND, 4., ((A, Contact(0.)),))
OPEN = State(0., ((LEFT, 1.),))
WRENCH = np.array([1., 2., 3., -4., 5., 6.])


def evidence(slide, normal=0., dt=1.):
    data = bind([point(slide=slide, normal=normal)],
                [point(slide=-100.)], dt=dt)
    names = ("force_on_body0_world_n", "torque_on_body0_contact_nm")
    columns = tuple(Column(k, v.dtype.str, (1, 3), v.tobytes())
                    for k, v in zip(names, WRENCH.reshape(2, 3)))
    times = np.array([dt, dt])
    clock = Column("duration_s", times.dtype.str, (2,), times.tobytes())
    return replace(data, columns=(*columns, clock))


def balance(work):
    energy = 1. + sum(work)
    modal = Modal(energy, 0., 0., ((A, work),))
    end = np.array([[0.], [np.sqrt(2 * energy)]])
    return Measurement(((LEFT, modal),), {LEFT: end})


def parabola(history):
    np.testing.assert_allclose(history[0].mean(axis=1), WRENCH)
    np.testing.assert_array_equal(history[0][:, 0], WRENCH)
    x = history[0][0, 1] - .5
    return balance(Work(0., .125 + (x - .25)**2))


@pytest.mark.parametrize("width", [0., .001])
def test_interior_and_tangent(width):
    data = evidence(-.125 - width**2)
    result = solve(OPEN, data, 0, MODEL, parabola)
    assert abs(result.fraction - .25) <= width + 1e-10
    assert result.state.time_s == 1.
    assert OPEN.time_s == 0.


def test_disjoint_regions_and_signed_return():
    def evaluate(history):
        x = history[0][0, 1] - .5
        return balance(Work((x - .5)**2, -(x - .5)**2))

    # Normal restricts x to [.1, .9], friction excludes (.3, .7).
    answer = solve(OPEN, evidence(.04, -.16), 0, MODEL, evaluate)
    assert .2 <= abs(answer.fraction - .5) <= .4


def test_no_slip_or_future_borrowing():
    with pytest.raises(Infeasible):
        solve(OPEN, evidence(0., -4.), 0, MODEL, parabola)
    fixed = replace(MODEL, second=FIRST)
    with pytest.raises(Infeasible):
        solve(OPEN, evidence(-.125), 0, fixed, parabola)


def test_zero_slip_and_fixed_load():
    flat = (1.,) * 4
    fixed = replace(MODEL, first=flat, second=flat)
    result = solve(OPEN, evidence(0.), 0, fixed,
                   lambda _: balance(Work(0., 0.)))
    assert result.state.banks == OPEN.banks


@pytest.mark.parametrize("model", [
    None, replace(MODEL, sample_rate=5.),
    replace(MODEL, first=(1., 0., 2., 1.)),
    replace(MODEL, first=(.5, 1., 1.5, 1.)),
    replace(MODEL, first=(1., 1., 1.5, 1.)),
    replace(MODEL, first=(1., -1., 3., 1.)),
])
def test_reject_invalid_model(model):
    with pytest.raises(ValueError):
        solve(OPEN, evidence(-1.), 0, model, parabola)


def test_missing_evidence():
    with pytest.raises(ValueError, match="wrench"):
        solve(OPEN, bind([point()]), 0, MODEL, parabola)


def test_inconsistent_impulse_clock():
    data = replace(evidence(-1.), columns=evidence(-1., dt=.99).columns)
    with pytest.raises(ValueError, match="duration"):
        solve(OPEN, data, 0, MODEL, parabola)


@pytest.mark.parametrize("shift", [1e-9, 1 / 48000])
def test_rebased_endpoint_must_preserve_absolute_span(shift):
    model = replace(MODEL, sample_rate=48000)
    data = evidence(-1., dt=4 / 48000)
    step = replace(data.clock[0], end_s=4 / 48000 + shift)
    with pytest.raises(ValueError, match="grid|duration"):
        solve(OPEN, replace(data, clock=(step,)), 0, model, parabola)


def test_rebased_clock_still_checks_actual_duration():
    model = replace(MODEL, sample_rate=48000)
    data = evidence(-1., dt=4 / 48000 + 1e-12)
    with pytest.raises(ValueError, match="measured duration"):
        solve(OPEN, data, 0, model, parabola)


def test_scale_relative_cancellation():
    data = bind([point(slide=-.3)])
    advance(EMPTY, data, trial(texture=.1 + .2))
    with pytest.raises(Infeasible):
        advance(EMPTY, data, trial(texture=.300000001))
    with pytest.raises(Infeasible):
        advance(EMPTY, bind([point()]), trial(texture=1e-100))


def test_native_retry(native_lib):
    initial = MOVING.copy()
    bank = BankInput(MODES, RADIATION, initial)
    attempts = []

    def evaluate(history):
        forces = history[0][:3]
        drive = Drive(np.zeros_like(forces), forces)
        attempts.append(forces.copy())
        return run(native_lib, {LEFT: bank}, {LEFT: {A: drive}}, 4)

    def cost(p):
        result = evaluate({0: WRENCH[:, None] * p})
        return result.banks[0][1].sources[0][1].friction_j

    low, high = sorted((FIRST, SECOND), key=cost)
    budget = (cost(low) + cost(high)) / 2
    attempts.clear()
    omega = 2 * np.pi * MODES[:, 0]
    energy = .5 * MODES[:, 2] @ (initial[1]**2 + (omega * initial[0])**2)
    state = State(0., ((LEFT, energy),))
    family = Family(high, low, SR, MODEL.contacts)
    data = evidence(-budget, dt=4 / SR)
    answer = solve(state, data, 0, family, evaluate)
    assert len(attempts) > 1
    np.testing.assert_array_equal(initial, MOVING)
    expected = evaluate({0: attempts[-1]})
    np.testing.assert_array_equal(answer.measurement.terminal[LEFT],
                                  expected.terminal[LEFT])
