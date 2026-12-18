"""CPU contracts for pure-rolling Bench contact activity."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.audio_activity import activity_score
from sensetwin.envs.sim2real_bench.audio_contact_samples import (
    ContactAudioObserver,
)

PAIR = ("pair", ("A0", "A1"), ("B0", "B1"))


class _Recorder:
    def __init__(self) -> None:
        self.sample = None

    def observe(self, sample):
        self.sample = sample
        return None

    def activity(self, sample):
        return activity_score(sample)


class _Manager:
    def __init__(self) -> None:
        self.model = SimpleNamespace(
            shape_label=("A0", "B0", "A1", "B1"),
            shape_body=np.arange(4),
            shape_world=np.zeros(4, dtype=np.int64),
            body_com=np.zeros((4, 3)),
        )
        self.state = SimpleNamespace(
            body_q=self._poses(), body_qd=np.zeros((4, 6)),
        )
        self.contacts = SimpleNamespace(
            rigid_contact_shape0=np.asarray((0, 2)),
            rigid_contact_shape1=np.asarray((1, 3)),
            rigid_contact_point0=np.zeros((2, 3)),
            rigid_contact_point1=np.zeros((2, 3)),
            rigid_contact_normal=np.tile((1.0, 0.0, 0.0), (2, 1)),
            force=np.zeros((2, 6)),
            rigid_contact_count=np.asarray((2,)),
        )

    @staticmethod
    def _poses() -> np.ndarray:
        poses = np.zeros((4, 7))
        poses[:, 3] = 1.0
        return poses

    def get_model(self):
        return self.model

    def get_state_0(self):
        return self.state

    def get_contacts(self):
        return self.contacts


def _observer() -> ContactAudioObserver:
    observer = ContactAudioObserver(_Manager(), [PAIR])
    observer.detector_type = _Recorder
    return observer


def _sample(observer, time_s: float, loads=(5.0, 5.0), count=2) -> None:
    manager = observer.manager
    manager.contacts.force[:, 0] = loads
    manager.contacts.rigid_contact_count[:] = count
    observer.capture_pre_step()
    observer.sample(time_s)


def _last_sample(observer):
    return observer.detectors[(0, PAIR[0])].sample


def test_pure_roll_drives_activity_from_frozen_pre_step_motion() -> None:
    observer = _observer()
    manager = observer.manager
    manager.state.body_qd[0, 5] = 0.008
    _sample(observer, 0.0, count=1)
    manager.state.body_qd[:] = 0.0

    events, activity = observer.drain(0)
    sample = _last_sample(observer)

    assert sample.closing_speed_m_s == 0.0
    assert sample.slip_speed_m_s == 0.0
    assert sample.rolling_speed_rad_s == pytest.approx(0.008)
    assert activity == pytest.approx(0.2)
    assert events == []


def test_held_sample_without_relative_motion_is_silent() -> None:
    observer = _observer()
    manager = observer.manager
    manager.state.body_qd[0, 5] = 0.008
    _sample(observer, 0.0, count=1)
    observer.drain(0)
    manager.state.body_qd[:] = 0.0

    _sample(observer, 0.02, count=1)
    events, activity = observer.drain(0)

    assert _last_sample(observer).rolling_speed_rad_s == 0.0
    assert activity == 0.0
    assert events == []


@pytest.mark.parametrize(
    ("loads", "expected"),
    (((1.0, 3.0), 0.01), ((0.0, 0.0), 0.008)),
    ids=("load-weighted", "unweighted-zero-load"),
)
def test_observer_aggregates_pair_relative_angular_speed(loads, expected):
    observer = _observer()
    manager = observer.manager
    manager.state.body_qd[0, 5] = 0.004
    manager.state.body_qd[2, 5] = 0.012

    _sample(observer, 0.0, loads=loads)

    sample = _last_sample(observer)
    assert sample.rolling_speed_rad_s == pytest.approx(expected)


def test_no_row_sample_has_zero_rolling_and_activity() -> None:
    observer = _observer()
    observer.manager.state.body_qd[0, 5] = 0.008

    _sample(observer, 0.0, count=0)
    events, activity = observer.drain(0)

    sample = _last_sample(observer)
    assert sample.occupied is False
    assert sample.rolling_speed_rad_s == 0.0
    assert activity == 0.0
    assert events == []
