"""Real CPU Newton integration with analytic acoustic stand-ins."""

import numpy as np
import pytest

from sensetwin.sim.backends.newton_pick import FreePick
from sensetwin.sim.backends.pick_feedback import (
    Load,
    UnresolvedInterval,
    advance,
    port_work,
)

FORCE = (0., 2., 0.)
POINT = (4., 0., 0.)


@pytest.fixture
def pick():
    return FreePick(2., .5, position=(3., 0., 0.), acoustic=0)


def test_private_wrench_and_single_adoption(pick):
    opening = pick.motion
    rejected = pick.trial(.1, FORCE, POINT)
    assert pick.motion is opening
    with pytest.raises(RuntimeError, match="pending"):
        pick.trial(.1)
    pick.discard(rejected)
    actual = pick.trial(.1, FORCE, POINT)
    assert actual == rejected
    with pytest.raises(RuntimeError, match="stale"):
        pick.commit(rejected, 1)
    pick.commit(actual, 1)
    assert pick.acoustic == 1
    with pytest.raises(RuntimeError, match="stale"):
        pick.commit(actual, 2)
    assert actual.velocity == pytest.approx((0., -.1, 0.))
    assert actual.position == pytest.approx((3., -.01, 0.))
    assert actual.angular == pytest.approx((0., 0., -.4))
    assert actual.orientation[2] == pytest.approx(-.02 / np.hypot(1, .02))
    assert port_work(opening, actual, .1, FORCE, POINT) == pytest.approx(-.1)
    free = pick.trial(.1)
    assert free.velocity == actual.velocity
    assert free.angular == pytest.approx(actual.angular)
    assert free.position == pytest.approx((3., -.02, 0.))


def test_same_step_velocity_feedback():
    pick = FreePick(.5, .1, velocity=(1., 0., 0.), acoustic=0)
    attempts = []

    def damper(state, start, end, dt):
        attempts.append((state, start))
        speed = end.velocity[0]
        return Load((speed, 0., 0.), start.position, dt * speed**2, state + 1)

    result = advance(pick, .1, damper)
    initial = attempts[0][1]
    assert attempts == [(0, initial)] * result.attempts
    assert result.attempts > 1
    assert pick.motion.step == pick.acoustic == 1
    assert pick.motion.time == .1
    assert pick.motion.velocity[0] == pytest.approx(1 / 1.2)
    assert result.work_error <= 1e-9
    assert result.motion_error <= 1e-7
    advance(pick, .1, damper)
    assert pick.motion.velocity[0] == pytest.approx(1 / 1.2**2)
    assert pick.motion.step == pick.acoustic == 2


@pytest.mark.parametrize("resolved,work", [(False, -.1), (True, 10.)])
def test_rejected_pair_rolls_back(pick, resolved, work):
    opening = pick.motion

    def reject(*args):
        return Load(FORCE, POINT, work, 1, resolved)

    with pytest.raises(UnresolvedInterval, match=r"0.0, 0.1"):
        advance(pick, .1, reject, attempts=3, work_tol=1e-6)
    assert pick.motion is opening
    assert pick.acoustic == 0
    assert pick.trial(.1).velocity == opening.velocity


def test_exception_drops_private_state(pick):
    opening = pick.motion

    def malformed(*args):
        return Load(FORCE, POINT, None, 1)

    with pytest.raises(TypeError):
        advance(pick, .1, malformed)
    assert pick.motion is opening
    assert pick.acoustic == 0
    assert pick.trial(.1).velocity == opening.velocity


def test_event_retry_accepts_one_impulse(pick):
    calls = []

    def later(state, opening, guess, dt):
        calls.append(guess)
        work = port_work(opening, guess, dt, FORCE, POINT)
        return Load(FORCE, POINT, work, state + 1, len(calls) == 3)

    result = advance(pick, .1, later)
    assert result.attempts == 3
    assert pick.motion.velocity[1] == pytest.approx(-.1)
    assert pick.motion.angular[2] == pytest.approx(-.4)
    assert pick.motion.step == pick.acoustic == 1


def _constant_force_error(steps):
    pick = FreePick(2., .5)

    def constant(state, opening, closing, dt):
        work = dt * 2 * closing.velocity[1]
        return Load(FORCE, opening.position, work, None)

    for _ in range(steps):
        advance(pick, .1 / steps, constant)
    assert pick.motion.velocity[1] == pytest.approx(-.1)
    return abs(pick.motion.position[1] + .005)


def test_halving_reduces_displacement_error():
    coarse = _constant_force_error(1)
    fine = _constant_force_error(2)
    assert fine == pytest.approx(coarse / 2)


def test_private_buffers_and_empty_scene(pick):
    model = pick._model
    assert model.device.is_cpu
    assert model.shape_count == 0
    assert model.body_count == 1
    base = pick._base.state
    arrays = (base.body_q, base.body_qd, base.body_f, model.joint_f)
    before = [array.numpy().copy() for array in arrays]
    motion = pick.trial(.1, FORCE, POINT)
    pick.discard(motion)
    for array, snapshot in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(array.numpy(), snapshot)
