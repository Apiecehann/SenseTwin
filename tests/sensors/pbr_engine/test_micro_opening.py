"""Independent continuous dynamics and conservation tests for one patch."""

from dataclasses import replace
from math import cos, fsum, sin

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from sensetwin.sensors.audio.pbr_engine.physics.micro_opening import (
    Infeasible, Measurement, Motion, Patch, Port, State, _trial, refine,
)

A = Port(.01, 1.e5, 1.)
B = Port(.02, 2.e5, 2.)
PATCH = Patch(A, B, 1.e-5, 1.e10, 1.e6)
ZERO = Motion(0., 0.)
LOADED = State(Motion(1.e-5, 0.), Motion(.5e-5, 0.), -2.5e-5)
H = 1 / 48000


def _measure(patch, state, n, gap, dt=H):
    step = Measurement(n, dt, 0., gap, 0.)
    samples = _trial(patch, state, step, gap)
    return replace(step, impulse_ns=dt * fsum(s.force_n for s in samples))


def _energy(patch, state, history):
    for sample in history:
        change = patch.energy(sample.state) - patch.energy(state)
        expected = sample.work_j - sample.loss_j
        assert change == pytest.approx(expected, abs=2.e-18)
        assert sample.loss_j >= 0
        assert sample.force_n >= 0
        state = sample.state


def test_equilibrium_and_pressure_limit():
    step = Measurement(48, H, 48 * H, LOADED.gap_m, 0.)
    samples = refine(PATCH, LOADED, step)
    np.testing.assert_allclose([s.force_n for s in samples], 1.)
    _energy(PATCH, LOADED, samples)
    with pytest.raises(Infeasible, match="pressure"):
        refine(replace(PATCH, max_pressure_pa=9.e4), LOADED, step)


def test_release_free_decay_recontact():
    release = _measure(PATCH, LOADED, 16, 4.e-5)
    first = refine(PATCH, LOADED, release)
    assert first[0].force_n > 0 == first[-1].force_n
    detached = first[-1].state
    idle = Measurement(80, H, 0., detached.gap_m, 0.)
    second = refine(PATCH, detached, idle)
    assert not any(s.force_n for s in second)
    end = second[-1].state
    assert 0 < PATCH.energy(end) < PATCH.energy(detached)
    third = refine(PATCH, end, _measure(PATCH, end, 24, -3.e-5))
    assert third[0].force_n == 0 < third[-1].force_n
    _energy(PATCH, LOADED, first + second + third)


def test_measured_error_and_rejection():
    exact = _measure(PATCH, LOADED, 12, 1.e-5)
    step = replace(exact, end_gap_m=1.2e-5, gap_error_m=3.e-6)
    samples = refine(PATCH, LOADED, step)
    assert samples[-1].state.gap_m == pytest.approx(exact.end_gap_m)
    assert H * fsum(s.force_n for s in samples) == pytest.approx(
        step.impulse_ns, rel=1.e-12)
    _energy(PATCH, LOADED, samples)
    for error in (0., 1.e-6):
        with pytest.raises(Infeasible, match="impulse"):
            refine(PATCH, LOADED, replace(step, gap_error_m=error))
    assert samples == refine(PATCH, LOADED, step)


def test_nonbearing_patch_and_missing_evidence():
    state = State(ZERO, ZERO, 2.e-5)
    step = Measurement(8, H, 1.e-7, state.gap_m, 0.)
    with pytest.raises(Infeasible):
        refine(PATCH, state, step)
    with pytest.raises(Infeasible):
        refine(PATCH, LOADED, replace(step, impulse_ns=0.))
    with pytest.raises(ValueError):
        replace(PATCH, foundation_pa_m=np.nan)
    with pytest.raises(ValueError):
        replace(A, damping_ns_m=-1.)


def _rhs(t, y):
    x, v, z, w, _ = y
    force = 1.e5 * max(0., -x - z - 5.e-6)
    return (v, (force - 1.e5*x - v) / .01,
            w, (force - 2.e5*z - 2*w) / .02, force)


def test_vibration_reopens_and_returns_with_fixed_gap():
    initial = State(Motion(0., -.1), ZERO, 5.e-6)
    expected = solve_ivp(
        _rhs, (0., .004), [0., -.1, 0., 0., 0.],
        method="DOP853", rtol=1.e-12, atol=1.e-16, max_step=H / 2)
    assert expected.success
    errors = []
    for n in (96, 192, 384):
        step = _measure(PATCH, initial, n, initial.gap_m, .004 / n)
        samples = refine(PATCH, initial, step)
        forces = np.array([s.force_n for s in samples])
        assert np.count_nonzero(np.diff(forces > 0)) >= 3
        end = samples[-1].state
        actual = np.array([*end.a, *end.b, step.impulse_ns])
        scale = np.array([3.e-5, .1, 3.e-5, .1, .001])
        errors.append(np.linalg.norm((actual - expected.y[:, -1]) / scale))
        _energy(PATCH, initial, samples)
    assert errors[-1] < .002
    assert errors[-1] < errors[1] / 2 < errors[0] / 4


def test_analytic_free_solution():
    patch = replace(PATCH, a=Port(.01, 1.e4, 0.))
    state = State(Motion(1.e-5, 0.), ZERO, 2.e-5)
    step = Measurement(48, H, 0., state.gap_m, 0.)
    end = refine(patch, state, step)[-1].state
    np.testing.assert_allclose(end.a, (1.e-5*cos(1), -.01*sin(1)),
                               rtol=1.e-4)


def test_partition_invariance():
    state = State(Motion(0., -.1), ZERO, 5.e-6)
    whole = _measure(PATCH, state, 192, state.gap_m)
    samples = refine(PATCH, state, whole)
    parts = ()
    for _ in range(24):
        step = _measure(PATCH, state, 8, state.gap_m)
        parts += refine(PATCH, state, step)
        state = parts[-1].state
    assert parts == samples


def test_fixed_independent_impulse_under_refinement():
    # Integrate prescribed closure with an independent continuous solver.
    initial = State(ZERO, ZERO, 5.e-6)

    def closing(t, y):
        x, v, z, w, _ = y
        force = 1.e5 * max(0., .05*t - x - z - 5.e-6)
        return (v, (force - 1.e5*x - v)/.01,
                w, (force - 2.e5*z - 2*w)/.02, force)

    ref = solve_ivp(closing, (0., .0005), np.zeros(5), rtol=1.e-11,
                    atol=1.e-16, max_step=H / 4)
    assert ref.success
    impulse = ref.y[-1, -1]
    errors = []
    for n in (12, 24, 48):
        step = Measurement(n, .0005/n, impulse, -20.e-6, .5e-6)
        samples = refine(PATCH, initial, step)
        actual = step.dt_s * fsum(s.force_n for s in samples)
        assert actual == pytest.approx(impulse, rel=1.e-11, abs=0.)
        errors.append(abs(samples[-1].state.gap_m - step.end_gap_m))
    assert errors[-1] < errors[0] / 4


def benchmark():
    from statistics import median
    from timeit import repeat

    exact = _measure(PATCH, LOADED, 8, 1.e-5)
    fit = replace(exact, end_gap_m=1.2e-5, gap_error_m=3.e-6)
    for step in (exact, fit):
        times = repeat(lambda: refine(PATCH, LOADED, step),
                       number=500, repeat=5)
        print(step, median(times) * 1.e6 / 500, "us/substep")


if __name__ == "__main__":
    benchmark()
