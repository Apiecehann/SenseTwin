"""CPU contracts for causal Bench contact approach history."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.audio_contact_history import (
    ApproachHistory,
    point_velocity,
)
from sensetwin.envs.sim2real_bench.audio_contact_samples import (
    ContactAudioObserver,
)

PAIR = ("pair", ("A",), ("B",))


def test_point_velocity_matches_numpy_cross_products() -> None:
    rng = np.random.default_rng(42)
    poses = rng.normal(size=(64, 7))
    twists = rng.normal(size=(64, 6))
    com = rng.normal(size=(64, 3))
    for body, point in enumerate(rng.normal(size=(64, 3))):
        q = poses[body, 3:]
        q = q / np.linalg.norm(q)
        xyz = q[:3]
        offset = com[body] + 2.0 * (
            q[3] * np.cross(xyz, com[body])
            + np.cross(xyz, np.cross(xyz, com[body]))
        )
        center = poses[body, :3] + offset
        expected = twists[body, :3] + np.cross(
            twists[body, 3:], point - center,
        )
        actual = point_velocity(body, point, poses, twists, com)
        assert actual.tobytes() == expected.tobytes()


class _Manager:
    def __init__(self, worlds: int = 1) -> None:
        bodies = 2 * worlds
        indices = np.arange(worlds)
        self.model = SimpleNamespace(
            shape_label=tuple(
                label for world in range(worlds) for label in ("A", "B")
            ),
            shape_body=np.arange(bodies),
            shape_world=np.repeat(indices, 2),
            body_com=np.zeros((bodies, 3)),
        )
        self.state = SimpleNamespace(
            body_q=self._poses(bodies), body_qd=np.zeros((bodies, 6)),
        )
        normals = np.tile((1.0, 0.0, 0.0), (worlds, 1))
        self.contacts = SimpleNamespace(
            rigid_contact_shape0=2 * indices,
            rigid_contact_shape1=2 * indices + 1,
            rigid_contact_point0=np.zeros((worlds, 3)),
            rigid_contact_point1=np.zeros((worlds, 3)),
            rigid_contact_normal=normals,
            force=np.zeros((worlds, 6)),
            rigid_contact_count=np.asarray((worlds,)),
        )

    @staticmethod
    def _poses(bodies: int) -> np.ndarray:
        poses = np.zeros((bodies, 7))
        poses[:, 3] = 1.0
        return poses

    def get_model(self):
        return self.model

    def get_state_0(self):
        return self.state

    def get_contacts(self):
        return self.contacts


class _Recorder:
    def __init__(self) -> None:
        self.sample = None

    def observe(self, sample):
        self.sample = sample
        return None

    def activity(self, sample):
        return 0.0


def _observer(worlds: int = 1) -> ContactAudioObserver:
    observer = ContactAudioObserver(_Manager(worlds), [PAIR], worlds)
    observer.detector_type = _Recorder
    return observer


def _sample(observer, time_s: float, world: int = 0, *, load: float = 0.0,
            closing: float = 0.0) -> None:
    manager = observer.manager
    manager.contacts.force[world, 0] = load
    manager.state.body_qd[2 * world, 0] = closing
    observer.capture_pre_step()
    observer.sample(time_s, world=world)


def _last_sample(observer, world: int = 0):
    return observer.detectors[(world, PAIR[0])].sample


def test_initial_motion_only_row_is_not_approach_history() -> None:
    observer = _observer()
    observer.manager.contacts.rigid_contact_count = np.asarray((0,))
    _sample(observer, 0.0, closing=0.08)

    observer.manager.contacts.rigid_contact_count = np.asarray((1,))
    _sample(observer, 0.02, load=1.0)

    sample = _last_sample(observer)
    assert sample.closing_speed_m_s == pytest.approx(0.0)
    assert sample.occupied is True


def test_initial_positive_contact_is_silent_without_motion_history() -> None:
    observer = _observer()
    observer.manager.contacts.rigid_contact_count = np.asarray((0,))
    _sample(observer, 0.0, closing=0.08)

    observer.manager.contacts.rigid_contact_count = np.asarray((1,))
    _sample(observer, 0.02, load=1.0)
    events, _activity = observer.drain(0)

    assert events == []
    assert _last_sample(observer).closing_speed_m_s == pytest.approx(0.0)


def test_history_uses_only_states_after_last_positive_contact() -> None:
    observer = _observer()
    _sample(observer, 0.0, closing=0.40)
    _sample(observer, 0.02, load=1.0, closing=0.03)
    _sample(observer, 0.04, closing=0.20)

    _sample(observer, 0.06, load=1.0)

    assert _last_sample(observer).closing_speed_m_s == pytest.approx(0.20)


def test_sustained_positive_load_keeps_current_closing() -> None:
    observer = _observer()
    _sample(observer, 0.0, load=1.0, closing=0.08)

    _sample(observer, 0.02, load=1.0)

    assert _last_sample(observer).closing_speed_m_s == pytest.approx(0.0)


def test_history_older_than_window_is_expired() -> None:
    observer = _observer()
    _sample(observer, 0.0, closing=0.20)

    _sample(observer, 0.27, load=1.0)

    assert _last_sample(observer).closing_speed_m_s == pytest.approx(0.0)


def test_world_sampling_does_not_duplicate_history() -> None:
    observer = _observer(worlds=2)
    _sample(observer, 0.0, world=0, closing=0.08)
    _sample(observer, 0.0, world=0, closing=0.08)
    _sample(observer, 0.0, world=1, closing=0.08)

    assert len(observer.history._states[0]) == 1
    assert observer.history._states.get(1, []) == []
    _sample(observer, 0.02, world=0, load=1.0)
    _sample(observer, 0.02, world=1, closing=0.08)
    _sample(observer, 0.04, world=1, load=1.0)
    assert _last_sample(observer, 0).closing_speed_m_s == pytest.approx(0.08)
    assert _last_sample(observer, 1).closing_speed_m_s == pytest.approx(0.08)


def test_partial_reset_clears_only_selected_world_history() -> None:
    observer = _observer(worlds=2)
    _sample(observer, 0.0, world=0, closing=0.08)
    _sample(observer, 0.0, world=1, closing=0.08)
    observer.reset([0])

    _sample(observer, 0.02, world=0, load=1.0)
    _sample(observer, 0.02, world=1, closing=0.08)
    _sample(observer, 0.04, world=1, load=1.0)

    assert _last_sample(observer, 0).closing_speed_m_s == pytest.approx(0.0)
    assert _last_sample(observer, 1).closing_speed_m_s == pytest.approx(0.08)


def test_initial_contact_without_history_has_zero_closing() -> None:
    observer = _observer()

    _sample(observer, 0.0, load=1.0, closing=0.03)

    assert _last_sample(observer).closing_speed_m_s == pytest.approx(0.0)


def test_initial_multiple_rows_do_not_seed_approach_history() -> None:
    manager = _Manager()
    manager.model = SimpleNamespace(
        shape_label=("A0", "B0", "A1", "B1"),
        shape_body=np.arange(4), shape_world=np.zeros(4, dtype=np.int64),
        body_com=np.zeros((4, 3)),
    )
    manager.state = SimpleNamespace(
        body_q=manager._poses(4), body_qd=np.zeros((4, 6)),
    )
    manager.contacts = SimpleNamespace(
        rigid_contact_shape0=np.asarray((0, 2)),
        rigid_contact_shape1=np.asarray((1, 3)),
        rigid_contact_point0=np.zeros((2, 3)),
        rigid_contact_point1=np.zeros((2, 3)),
        rigid_contact_normal=np.tile((1.0, 0.0, 0.0), (2, 1)),
        force=np.zeros((2, 6)), rigid_contact_count=np.asarray((2,)),
    )
    observer = ContactAudioObserver(manager, [PAIR])
    observer.detector_type = _Recorder
    manager.state.body_qd[0, 0] = 0.08
    manager.state.body_qd[2, 0] = 0.02
    observer.capture_pre_step()
    observer.sample(0.0)

    manager.state.body_qd[:] = 0.0
    manager.contacts.force[:, 0] = (1.0, 3.0)
    observer.capture_pre_step()
    observer.sample(0.02)

    assert _last_sample(observer).closing_speed_m_s == pytest.approx(0.0)


def test_peak_query_never_reads_future_state() -> None:
    manager = _Manager()
    history = ApproachHistory()
    manager.state.body_qd[0, 0] = 0.08
    history.record(0, 0.0, manager.state.body_q, manager.state.body_qd)
    future = manager.state.body_qd.copy()
    future[0, 0] = 0.50
    history.record(0, 0.04, manager.state.body_q, future)

    peak = history.peak_closing(
        0, PAIR[0], 0.02, np.zeros(3), np.zeros(3),
        np.asarray((1.0, 0.0, 0.0)), 0, 1, manager.model.body_com,
    )

    assert peak == pytest.approx(0.08)
