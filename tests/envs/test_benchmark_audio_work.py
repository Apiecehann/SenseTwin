"""Bench contact work, overlap, lifecycle and driver contracts."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)
from tests.sim.test_newton_contact_accumulator import (
    _array, _contacts, _model,
)

from sensetwin.envs.sim2real_bench.audio_lifecycle import (
    ContactAudioLifecycle,
)
from sensetwin.envs.sim2real_bench.harness_state import PreviewState


def _scene():
    poses = np.zeros((4, 7))
    poses[:, 6] = 1.0
    poses[:, :3] = (1, 2, 3)
    state = SimpleNamespace(body_q=poses, body_qd=np.zeros((4, 6)))
    model = SimpleNamespace(
        shape_label=("A", "B", "A", "B"),
        shape_body=np.arange(4),
        shape_world=np.array([0, 0, 1, 1]),
        body_com=np.zeros((4, 3)),
    )
    contacts = SimpleNamespace(
        rigid_contact_shape0=np.array([0, 3]),
        rigid_contact_shape1=np.array([1, 2]),
        rigid_contact_normal=np.array([[1, 0, 0], [-1, 0, 0]]),
        rigid_contact_point0=np.zeros((2, 3)),
        rigid_contact_point1=np.zeros((2, 3)),
        rigid_contact_count=np.array([2]),
        force=np.zeros((2, 6)),
    )
    manager = SimpleNamespace(
        get_model=lambda: model, get_state_0=lambda: state,
        get_contacts=lambda: contacts,
    )
    env = ContactAudioLifecycle()
    env.num_envs = 2
    env.sim = SimpleNamespace(physics_manager=manager)
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.01))
    env.cfg.decimation = 1
    env.cfg.sim.physics = SimpleNamespace(num_substeps=1)
    env._episodes = [
        SimpleNamespace(context=SimpleNamespace(time_s=0.01))
        for _ in range(2)
    ]
    env.task = SimpleNamespace(contact_pairs=[("pair", ("A",), ("B",))])
    env.enable_contact_audio()
    observer = env._contact_audio_observer
    observer.capture_pre_step()
    observer.sample(0.0)
    return env, observer, state, contacts


def _capture(env, state, contacts):
    acc = PairAcousticAccumulator(
        "cpu", 4, capture_substeps=True, substep_force_capacity=16)
    acc.bind(_model(shape_world=(0, 0, 1, 1)))
    preview = getattr(env, "_preview_audio", None)
    archive = getattr(preview, "evidence", None)
    start = getattr(archive, "start_s", 0.01)
    acc.seek(start, getattr(archive, "index", 1))
    steps = env.cfg.sim.physics.num_substeps
    dt = env.cfg.sim.dt / steps
    before = SimpleNamespace(
        body_q=_array(state.body_q, wp.transform),
        body_qd=_array(state.body_qd, wp.spatial_vector),
    )
    solved = _contacts(
        [(0, 1), (3, 2)], contacts.force,
        normals=contacts.rigid_contact_normal.tolist(),
    )
    for index in range(steps):
        rows = solved if index == steps // 2 else _contacts([], [])
        acc.capture(rows, before, None, dt, state_post=before)
    try:
        summary = acc.read_summary(start + env.cfg.sim.dt)
    finally:
        acc.close()
    env._read_work(summary)


def _solve(steps=1):
    env, observer, state, contacts = _scene()
    state.body_qd[::2] = (1, 2, 0, 3, 4, 0)
    observer.capture_pre_step()
    contacts.force[0] = (-5, -6, 0, -7, -8, 0)
    contacts.force[1] = -contacts.force[0]
    env.cfg.sim.physics.num_substeps = steps
    _capture(env, state, contacts)
    state.body_qd[:] = 0
    observer.sample(0.01)
    return env


def test_pair_work_uses_frozen_motion_and_raw_shape_order():
    env = _solve()
    first, = env.drain_contact_work(0)
    second, = env.drain_contact_work(1)
    assert first == second
    assert first.friction_work_j == pytest.approx(0.12)
    assert first.rolling_work_j == pytest.approx(0.32)
    assert first.spin_work_j == pytest.approx(0.21)
    assert first.slip_speed_m_s == 2
    assert first.rolling_speed_rad_s == 4
    assert first.spin_speed_rad_s == 3
    assert env.drain_contact_work(0) == []


def test_driver_preserves_overlapping_work_and_impact(tmp_path):
    env = _solve()
    env._reset_contact_audio([1])
    assert env.drain_contact_work(1) == []
    state = PreviewState(writer=None, total_steps=345, tactile_type="none")
    state.contact_impacts, _ = env.drain_contact_audio()
    state.friction = env.drain_contact_work()
    state.finish(tmp_path, None, [])
    with np.load(tmp_path / "contact_driver.npz") as driver:
        hit, = json.loads(driver["impact_events_json"].item())
        work, = json.loads(driver["friction_json"].item())
        assert hit["time"] == work["time_s"] == 0.01
        assert hit["position_m"] == work["position_m"] == [1, 2, 3]
        assert hit["energy"] == pytest.approx(0.0018 * 5 * 1.15)
        assert work["rolling_work_j"] == pytest.approx(0.32)
        assert driver["duration_s"].item() == 11.5


def test_motion_or_load_alone_does_no_work():
    env, observer, state, contacts = _scene()
    contacts.force[0] = (-5, -6, 0, -7, -8, 0)
    observer.capture_pre_step()
    observer.sample(0.01)
    _capture(env, state, contacts)
    state.body_qd[0] = (0, 2, 0, 3, 4, 0)
    contacts.force[0, 1:] = 0
    observer.capture_pre_step()
    observer.sample(0.02)
    _capture(env, state, contacts)
    assert env.drain_contact_work() == []
    assert env.drain_contact_audio()[1] > 0


def test_rolling_work_without_slip_or_activity():
    env, observer, state, contacts = _scene()
    contacts.force[0] = (-1, 0, 0, 0, -0.001, 0)
    state.body_qd[0, 4] = 0.001
    observer.capture_pre_step()
    observer.sample(0.01)
    _capture(env, state, contacts)
    record, = env.drain_contact_work()
    assert record.rolling_work_j == pytest.approx(1e-8)
    assert record.spin_work_j == record.friction_work_j == 0
    assert env.drain_contact_audio()[1] == 0


@pytest.mark.parametrize("steps", [4, 12])
def test_work_survives_empty_first_and_last_substeps(steps):
    env = _solve(steps)
    row, = env.drain_contact_work()
    assert row.dt_s == pytest.approx(0.01 / steps)
    assert row.time_s == pytest.approx(0.015)
    assert row.friction_work_j == pytest.approx(0.12 / steps)
    assert row.rolling_work_j == pytest.approx(0.32 / steps)
    assert row.spin_work_j == pytest.approx(0.21 / steps)


def test_shape_pairs_share_one_load_weighted_interval():
    env, *_ = _scene()
    arrays = dict(
        shape0=np.array([0, 0]), shape1=np.array([1, 3]),
        world=np.zeros(2), substep_index=np.zeros(2),
        midpoint_world_m=np.array([[1, 2, 3], [5, 2, 3]]),
    )
    for key in (
        "normal_impulse_ns", "friction_work_j", "rolling_work_j",
        "spin_work_j", "slip_speed_m_s", "rolling_speed_rad_s",
        "spin_speed_rad_s",
    ):
        arrays[key] = np.array([1., 3.])
    env._append_work(SimpleNamespace(arrays=arrays))
    row, = env.drain_contact_work()
    assert row.position_m == (4, 2, 3)
    assert row.slip_speed_m_s == 2.5
    assert row.rolling_speed_rad_s == 2.5
    assert row.spin_speed_rad_s == 2.5
    assert row.friction_work_j == row.rolling_work_j == row.spin_work_j == 4
