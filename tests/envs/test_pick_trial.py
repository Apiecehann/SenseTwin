"""Real CPU reaction to the nonlinear native string and exterior."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.pick_trial import (
    free_string_pick,
    string_trial,
)
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.physics.exterior_fit import LossSource
from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import Body, String
from sensetwin.sensors.audio.pbr_engine.physics.string_pick import Pick
from sensetwin.sim.backends.pick_feedback import UnresolvedInterval, advance

MASS = .001
START = (0., -.0024, .001)
SPEED = (0., 2., 0.)


def _pick():
    body = Body([2 * np.pi * 130], [3.])
    wire = String(.5, .005, 50., 12000., .001, 1., 8, [[.1], [6.], [3.]])
    contact = Pick(0, 4, .002, 400., .12, .04)
    data = piston(np.linspace(100, 1000, 16), .1 / np.sqrt(np.pi), [1])
    source = LossSource("structural", "dry modal damping", False)
    return free_string_pick(
        MASS, 1e-6, START, SPEED, body, wire, contact, exterior=data,
        sources=[source], outward_trace=[[3.]], distances_m=[[1.]],
    )


def _run(n):
    pick = _pick()
    losses = work = drift = 0.
    forces = []
    for i in range(0, 144, n):
        before = np.array(pick.motion.velocity)
        result = advance(pick, n / SR, string_trial)
        block = pick.acoustic.block
        assert block.start_sample == i
        audit = block.audit()
        losses += audit.dissipated_j + audit.radiated_j
        work += audit.contact_j
        change = np.array(pick.motion.velocity) - before
        drift += .5 * MASS * (change @ change)
        forces.extend(step.pick_force_n for step in block.intervals)
    v = np.array(pick.motion.velocity)
    x = np.array(pick.motion.position)
    kinetic = .5 * MASS * (v @ v - 4)
    impulse = np.sum(forces, axis=0) / SR
    assert np.allclose(MASS * (v - SPEED), -impulse, atol=1e-9)
    assert abs(kinetic + work + drift) < 2e-9
    assert abs(work - losses - block.closing.stored_j) < 1e-12
    assert 0 < block.closing.stored_j < work
    assert v[1] < 1.95 and v[2] > .25
    assert x[1] < START[1] + 144 * SPEED[1] / SR
    assert pick.motion.angular == (0., 0., 0.)
    loaded = np.flatnonzero(np.linalg.norm(forces, axis=1))
    np.testing.assert_array_equal(loaded, np.arange(16, 94))
    assert result.load.force == (0., 0., 0.)
    return x, v, work, drift, block.closing.stored_j


def test_halving_feedback_interval():
    coarse, medium, fine, reference = map(_run, (8, 4, 2, 1))
    for a, b, c, d in zip(coarse, medium, fine, reference, strict=True):
        errors = [np.linalg.norm(y - d) for y in (a, b, c)]
        assert errors[1] < .55 * errors[0]
        assert errors[2] < .55 * errors[1]


def test_retry_does_not_duplicate_impulse():
    pick = _pick()
    dt = 8 / SR
    for _ in range(2):
        advance(pick, dt, string_trial)
    motion, state = pick.motion, pick.acoustic
    with pytest.raises(UnresolvedInterval):
        advance(pick, dt, string_trial, attempts=1)
    assert pick.motion is motion
    assert pick.acoustic is state
    assert state.session.position == 16
    result = advance(pick, dt, string_trial)
    assert result.attempts > 1
    assert pick.motion.step == 3
    assert pick.acoustic.session.position == 24
    assert state.session.position == 16
    impulse = np.array(result.load.force) * dt
    assert impulse[1] > 0
    change = np.array(pick.motion.velocity) - SPEED
    np.testing.assert_allclose(MASS * change, -impulse, atol=1e-10)
    assert result.work_error < 1e-10


def test_unaligned_step_keeps_both_clocks_at_rest():
    pick = _pick()
    with pytest.raises(ValueError, match="whole acoustic"):
        advance(pick, 1.5 / SR, string_trial)
    assert pick.motion.step == pick.acoustic.session.position == 0


def test_recoil_changes_next_contact_drive():
    pick = _pick()
    prescribed = pick.acoustic.session.checkpoint()
    dt = 8 / SR
    for _ in range(5):
        advance(pick, dt, string_trial)
    free = pick.trial(dt)
    pick.discard(free)
    trial = string_trial(pick.acoustic, pick.motion, free, dt)
    t = np.arange(1, 49)[:, None] / SR
    tips = np.array(START) + t * SPEED
    fixed = prescribed.render(0, np.zeros((48, 1)), tips)
    forces = [step.pick_force_n for step in fixed.intervals[-8:]]
    assert np.linalg.norm(np.mean(forces, axis=0) - trial.force) > .001
