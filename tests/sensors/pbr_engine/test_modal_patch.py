"""Stationary normal patch between two separate compiled vector banks."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from sensetwin.sensors.audio.pbr_engine.physics.micro_opening import (
    Infeasible, Measurement,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_patch import (
    Foundation, Site, evaluate, prepare,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from test_native_parity import native_lib
from test_point_trial import PAIR, scene

H = 1 / 48000
SITE = Site(0, (0, 1), PAIR, (0., 0., .01), (0., 0., 1.),
            Foundation(1.e-5, 1.e10, 1.e6))


@pytest.fixture
def patch(scene):
    held, = scene.plan.groups
    plan = compile_group_plan(held.group.members)
    return prepare(replace(scene, plan=plan), SITE)


def test_native(native_lib, patch):
    step = Measurement(48, H, .0001, -2.e-6, 2.e-6)
    result = evaluate(NativeBatch(native_lib), patch, patch.rest(), 0., step)
    assert np.sum(result.history.force_n) * H == pytest.approx(.0001)


def test_mismatched_propagator(native_lib, patch, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics import modal_patch

    original = modal_patch.forced_coefficients

    def wrong(modes, rate):
        coeff = original(modes, rate)
        coeff[:, 5] *= .9
        return coeff

    monkeypatch.setattr(modal_patch, "forced_coefficients", wrong)
    step = Measurement(48, H, .0001, -2.e-6, 2.e-6)
    with pytest.raises(Infeasible, match="diverged"):
        evaluate(NativeBatch(native_lib), patch, patch.rest(), 0., step)


def test_release_decay_recontact(native_lib, patch):
    batch = NativeBatch(native_lib)
    start = patch.rest()
    close = Measurement(48, H, .0001, -2.e-6, 2.e-6)
    loaded = evaluate(batch, patch, start, 0., close)
    for key, row in patch.pickups.items():
        drive = loaded.drives[key][SITE.event]
        np.testing.assert_allclose(drive.normal.sum(axis=1) * H,
                                   row * close.impulse_ns, atol=1e-18)
        assert not np.any(drive.friction)
        assert not np.any(start[key])
    opening = Measurement(48, H, 1.e-5, 12.e-6, 11.99e-6)
    released = _next(batch, patch, loaded, opening)
    assert released.history.force_n[0] > 0
    assert released.history.force_n[-1] == 0
    assert released.history.closing_work_j < 0
    gap = released.history.gap_m
    decay = _next(batch, patch, released, Measurement(48, H, 0., gap, 0.))
    assert not np.any(decay.history.force_n)
    assert 0 < _energy(decay) < _energy(released)
    assert sum(b.loss_j for _, b in decay.measurement.banks) > 0
    assert sum(b.radiated_j for _, b in decay.measurement.banks) > 0
    again = _next(batch, patch, decay,
                  Measurement(48, H, 1.e-5, -5.e-6, 5.e-6))
    assert again.history.force_n[0] == 0
    assert again.history.force_n[-1] > 0
    assert again.history.closing_work_j > 0


def _energy(result):
    return sum(b.stored_j for _, b in result.measurement.banks)


def _next(batch, patch, prior, step):
    state = prior.measurement.terminal
    result = evaluate(batch, patch, state, prior.history.gap_m, step)
    change = _energy(result) - _energy(prior)
    loss = sum(b.loss_j + b.radiated_j for _, b in result.measurement.banks)
    history = result.history
    total = change + loss + history.storage_change(SITE.law)
    assert total == pytest.approx(history.closing_work_j, abs=1e-19)
    return result


def test_unsupported(scene, native_lib, patch):
    with pytest.raises(ValueError, match="independent"):
        prepare(scene, SITE)
    with pytest.raises(ValueError, match="unit"):
        prepare(scene, replace(SITE, normal_a_to_b=(0., 0., 0.)))
    batch = NativeBatch(native_lib)
    fixed = Measurement(48, H, 0., -1.e-6, 0.)
    with pytest.raises(Infeasible, match="conflicts"):
        evaluate(batch, patch, patch.rest(), 0., fixed)
    with pytest.raises(ValueError, match="grid"):
        evaluate(batch, patch, patch.rest(), 0., replace(fixed, dt_s=2*H))


def test_refine():
    from scipy.integrate import solve_ivp
    from sensetwin.sensors.audio.pbr_engine.physics.modal_patch import coupled

    modes = np.array([[400., .3, .05, 1.], [600., .2, .1, 1.]])
    row = np.array([-1., .6])
    stiffness = (2 * np.pi * modes[:, 0]) ** 2
    damping = 2 * np.log(1000.) / modes[:, 1]

    def rhs(t, y):
        q, v = y[:2], y[2:4]
        force = SITE.law.stiffness * max(0., .002*t - row @ q)
        accel = row * force / modes[:, 2] - stiffness*q - damping*v
        return [*v, *accel, force]

    ref = solve_ivp(rhs, (0., .001), np.zeros(5),
                    rtol=1.e-11, atol=1.e-17)
    assert ref.success
    errors = []
    for n in (24, 48, 96):
        step = Measurement(n, .001/n, ref.y[-1, -1], -2.e-6, 1.e-7)
        result = coupled(SITE.law, modes, row, np.zeros((2, 2)), 0., step)
        errors.append(abs(result.gap_m - step.end_gap_m))
    assert errors[-1] < errors[1] / 3 < errors[0] / 9


def benchmark(batch, patch):
    from statistics import median
    from timeit import repeat

    start = patch.rest()
    fit = Measurement(8, H, 1.e-5, -2.e-6, 2.e-6)
    result = evaluate(batch, patch, start, 0., fit)
    exact = replace(fit, end_gap_m=result.history.gap_m, gap_error_m=0.)
    print("mode counts", [len(row) for row in patch.pickups.values()])
    for step in (exact, fit):
        times = repeat(lambda: evaluate(batch, patch, start, 0., step),
                       number=50, repeat=5)
        print(step, median(times) * 1.e6 / 50, "us/substep")
