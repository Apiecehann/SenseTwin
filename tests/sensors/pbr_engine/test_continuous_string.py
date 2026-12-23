"""Matched physical trials, independently of the discrete chain solver."""

from functools import partial

import numpy as np
import pytest
from scipy.special import roots_legendre

from sensetwin.sensors.audio.pbr_engine.physics.continuous_string import (
    Accuracy, Drive, Fields, Material, Unresolved, refine, simulate,
)

from tests.sensors.pbr_engine.string_reference_case import (
    EA, EI, K, L, M, MU, NORMAL, PICK_K, RATE, SAMPLES, T, drives, footprint,
)


def inputs(case, t):
    position, nut = drives(case, t)
    omega = np.pi/.004
    phase = omega*t
    active = t < .004
    speed = .005*omega*np.sin(2*phase)*active
    rate = .0004*omega*np.sin(phase)*active*(case == "tune")
    acceleration = .0004*omega**2*np.cos(phase)*active*(case == "tune")
    return Drive(position, speed, nut, rate, acceleration)


def trial(case, dynamic, modes, subdivisions, order=6, tolerance=1e-15,
          samples=SAMPLES, period=48, iterations=32):
    law = Material(L, MU, T, EA, EI, M, K, PICK_K)
    u, w = roots_legendre(modes + 10)
    x = (.4 + .1*u)*L
    patch = x, w*footprint(x)*.1*L
    fields = Fields(law, 1+(case == "pair"), modes, patch, NORMAL)
    accuracy = Accuracy(subdivisions, order, tolerance, iterations)
    times = np.arange(samples)/RATE
    return simulate(fields, partial(inputs, case), accuracy, dynamic,
                    times, period)


def test_failed_nonlinear_trial_and_retry():
    run = partial(trial, "tune", True, samples=30)
    initial = run(8, 1)
    with pytest.raises(Unresolved, match="iterations=1"):
        run(8, 1, iterations=1)
    retry = run(8, 1)
    for key in initial:
        np.testing.assert_array_equal(retry[key], initial[key])


def test_refinement_exhaustion_withholds_history():
    run = partial(trial, "pluck", False, samples=30)

    def reject(coarse, result):
        return dict(failed=["field"])

    with pytest.raises(Unresolved, match="field") as exc:
        refine(run, reject, (0., 29/RATE), 2, 8)
    assert "pressure" not in str(exc.value)
    assert str(exc.value).count("'config'") == 2


@pytest.mark.parametrize("case", ["tune", "pair"])
def test_loaded_history_and_refresh(case):
    a = trial(case, False, 16, 1)
    b = trial(case, True, 16, 2, period=37)
    assert len(a["events"]) == 4
    np.testing.assert_allclose(a["events"], b["events"], atol=1e-10)
    np.testing.assert_allclose(a["pressure"], b["pressure"], atol=1e-7)
    assert np.all(b["jump"] < [1e-13, 1e-10, 1e-13])
    assert abs(b["energy"]-b["nut_work"]-b["pick_work"]).max() < 1e-12
    assert b["second_energy"][-1] + b["nut_work"][-1] > 0.
    assert np.any(b["history"][-1, 1, :16])


def test_weak_bridge_and_pick_power():
    law = Material(L, MU, T, EA, EI, M, K, PICK_K)
    patch = (np.array([.2, .24]), np.array([.3, .7]))
    fields = Fields(law, 2, 12, patch, NORMAL)
    rng = np.random.default_rng(430)
    q = rng.normal(size=(1, fields.size))*1e-5
    v = rng.normal(size=q.shape)
    drive = inputs("pair", np.array([.002]))
    tension = np.array([T+10, T-12])
    rhs = fields.residual(q, drive, tension)[0]
    _, stiffness = fields.matrices(tension)
    power = np.sum((rhs-stiffness*q)*v)

    def energy(h):
        return fields.observe(q[0]+h*v[0], v[0], drive)[3]

    h = 1e-9
    slope = (energy(h)-energy(-h))/(2*h)
    np.testing.assert_allclose(power, -slope, rtol=1e-8)
