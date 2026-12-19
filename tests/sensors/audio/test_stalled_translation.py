"""Exercise the local translation bound on a fresh production capture."""
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_impact_lineage import (
    normal_binding,
)
from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_window,
)
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, Infeasible, Modal, State, Trial, Work, advance, assess,
)
from sensetwin.sensors.audio.pbr_engine.physics.stalled_translation import (
    _debit, _pair, _stalled, allowance,
)
from test_automatic_contact_newton_disk import DT, _elliptic, _step, scene

PAIR = (0, (0, 1))
BANK = (0, "bank")


def _settle(manager):
    a, b = manager.state, manager.model.state()
    a.joint_q.numpy()[7] = 3.
    control = manager.model.control()
    for _ in range(400):
        manager.pipeline.collide(a, manager._contacts)
        manager._solver.step(a, b, control, manager._contacts, DT)
        a, b = b, a
    manager.state = a


@pytest.fixture
def settled(scene):
    manager, runtime = scene
    _elliptic(manager)
    _settle(manager)
    _step(manager)
    runtime.capture(manager, DT, DT)
    binding, = bind_window((runtime.live_batch(),), (), {})
    binding = normal_binding(binding, interactions={PAIR})
    trial = Trial(0, DT, (), ((PAIR, Contact(0.)),))
    return binding, trial


def test_stalled(settled):
    binding, trial = settled
    state = State(0., ())
    result, checks = assess(state, binding, trial)
    raw, bound = checks[PAIR, "joint"]
    assert 0 < raw <= bound
    assert result.unallocated == ((PAIR, 0.),)
    assert advance(state, binding, trial) == result
    air = Contact(0., Work(1.e-23, 0.))
    with pytest.raises(Infeasible):
        advance(state, binding, replace(trial, contacts=((PAIR, air),)))
    source = Modal(1.e-23, 0., 0., ((PAIR, Work(1.e-23, 0.)),))
    opening = State(0., ((BANK, 0.),), (), ((PAIR, raw * .5),))
    with pytest.raises(Infeasible):
        advance(opening, binding, replace(trial, banks=((BANK, source),)))


def test_rounding():
    start = np.ones(3, np.float32)
    dt = np.float32(1.)
    speed = np.array([[2.**-24, -2.**-25, 2.**-26]] * 2)
    np.testing.assert_array_equal(_stalled(start, start, speed, dt),
                                  [False, False, True])


def test_unproven(settled):
    binding, trial = settled
    solve, = binding.clock[0].coupled_solves
    data = binding.contact_points()
    assert allowance(data, solve, trial) > 0.
    stale = replace(solve, solve_id="stale")
    assert allowance(data, stale, trial) == 0.
    for field in ("body_role", "final_velocity_dt", "body_pose_post",
                  "body_twist_pre", "body_twist_post"):
        copy = data[field].copy()
        copy.fill(0.)
        assert allowance({**data, field: copy}, solve, trial) == 0.
    del data["final_velocity_dt"]
    assert allowance(data, solve, trial) == 0.


def test_support_must_stay_fixed(settled):
    binding, _ = settled
    data = binding.contact_points()
    data["body_role"] = np.array([1, -1])
    data["body_pose_post"] = data["body_pose_pre"]
    for name in ("body_twist_pre", "body_twist_post"):
        data[name] = np.zeros_like(data[name])
    assert _pair(data, (0, 1), 0) == (0, 1)
    assert _pair(data, (1, 0), 0) == (0, -1)
    for field in ("body_pose_post", "body_twist_pre", "body_twist_post"):
        moved = data[field].copy()
        moved[0, 1, 0] += 1.
        assert _pair({**data, field: moved}, (0, 1), 0) is None
    data["body_role"][0] = -1
    assert _pair(data, (0, 1), 0) is None


def test_only_normal_translation_at_six_khz():
    dt = np.float32(1 / 6000)
    start = np.ones(3, np.float32)
    speed = np.array([[1.e-5, 0., 1.e-5]] * 2)
    mask = _stalled(start, start, speed, dt)
    rows = dict(normal_a_to_b=np.array([[0., 0., -1.]]),
                force_on_body0_world_n=np.array([[7., 0., 1.]]),
                relative_velocity_m_s=speed[:1],
                relative_angular_velocity_rad_s=np.ones((1, 3)),
                post_relative_angular_velocity_rad_s=np.ones((1, 3)),
                torque_on_body0_contact_nm=np.ones((1, 3)),
                duration_s=np.array([dt]), point_count=np.array([1]))
    assert _debit(rows, speed, mask) == float(dt) * 1.e-5
    for endpoint in range(2):
        closing = speed.copy()
        closing[endpoint, 2] *= -1
        assert _debit(rows, closing, mask) == 0.
