"""CPU coverage for valid no-contact rows and approach lifetime."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.audio_contact_samples import (
    ContactAudioObserver,
)

PAIR = ("pair", ("A",), ("B",))


class _Manager:
    def __init__(self) -> None:
        self.model = SimpleNamespace(
            shape_label=("A", "B"),
            shape_body=np.arange(2),
            shape_world=np.zeros(2, dtype=np.int64),
            body_com=np.zeros((2, 3)),
        )
        self.state = SimpleNamespace(
            body_q=np.asarray(((0, 0, 0, 1, 0, 0, 0),) * 2),
            body_qd=np.zeros((2, 6)),
        )
        self.contacts = SimpleNamespace(
            rigid_contact_shape0=np.asarray((0,)),
            rigid_contact_shape1=np.asarray((1,)),
            rigid_contact_point0=np.zeros((1, 3)),
            rigid_contact_point1=np.zeros((1, 3)),
            rigid_contact_normal=np.asarray(((1.0, 0.0, 0.0),)),
            force=np.zeros((1, 6)),
            rigid_contact_count=np.asarray((0,)),
        )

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


def _observer(recorder: bool = False) -> ContactAudioObserver:
    observer = ContactAudioObserver(_Manager(), [PAIR])
    if recorder:
        observer.detector_type = _Recorder
    return observer


def _sample(observer, time_s: float, *, load: float = 0.0,
            closing: float = 0.0) -> None:
    observer.manager.contacts.force[0, 0] = load
    observer.manager.state.body_qd[0, 0] = closing
    observer.capture_pre_step()
    observer.sample(time_s)


def _without_rows(observer, times) -> None:
    observer.manager.contacts.rigid_contact_count = np.asarray((0,))
    for time_s in times:
        _sample(observer, time_s)


def _with_row(observer) -> None:
    observer.manager.contacts.rigid_contact_count = np.asarray((1,))


def test_no_row_feeds_an_unoccupied_zero_sample() -> None:
    observer = _observer(recorder=True)

    _without_rows(observer, (0.02,))

    sample = observer.detectors[(0, PAIR[0])].sample
    assert sample.time_s == pytest.approx(0.02)
    assert sample.force_n == pytest.approx(0.0)
    assert sample.closing_speed_m_s == pytest.approx(0.0)
    assert sample.slip_speed_m_s == pytest.approx(0.0)
    assert sample.occupied is False


def test_diagnostic_quiet_gap_keeps_approach_until_first_contact() -> None:
    observer = _observer()
    _without_rows(observer, (0.0,))
    _with_row(observer)
    _sample(observer, 0.08, closing=0.082111)
    _without_rows(observer, np.arange(0.10, 0.21, 0.02))

    _with_row(observer)
    _sample(observer, 0.22, load=0.175, closing=0.009)
    events, _activity = observer.drain(0)

    assert len(events) == 1
    assert events[0].time_s == pytest.approx(0.22)
    assert events[0].closing_speed_m_s == pytest.approx(0.082111)


def test_recent_no_row_recontact_still_emits() -> None:
    observer = _observer()
    _without_rows(observer, (0.0,))
    _with_row(observer)
    _sample(observer, 0.02, closing=0.08)
    _without_rows(observer, (0.04, 0.06))

    _with_row(observer)
    _sample(observer, 0.08, load=1.0, closing=0.08)
    events, _activity = observer.drain(0)

    assert [event.time_s for event in events] == [0.08]


def test_latched_no_row_quiet_rearms_after_point_zero_eight() -> None:
    observer = _observer()
    _without_rows(observer, (0.0,))
    _with_row(observer)
    _sample(observer, 0.02, load=1.0, closing=0.08)
    _without_rows(observer, (0.04, 0.06, 0.08, 0.10, 0.12))
    _sample(observer, 0.13, closing=0.08)

    _with_row(observer)
    _sample(observer, 0.14, load=1.0, closing=0.08)
    events, _activity = observer.drain(0)

    assert [event.time_s for event in events] == [0.02, 0.14]


def test_no_row_quiet_longer_than_approach_window_expires() -> None:
    observer = _observer()
    _with_row(observer)
    _sample(observer, 0.0, closing=0.082111)
    _without_rows(observer, tuple(np.arange(0.02, 0.29, 0.02)))

    _with_row(observer)
    _sample(observer, 0.30, load=0.175, closing=0.009)
    events, _activity = observer.drain(0)

    assert events == []


def test_missing_arrays_do_not_feed_samples_or_history() -> None:
    observer = _observer(recorder=True)
    _without_rows(observer, (0.0,))
    detector = observer.detectors[(0, PAIR[0])]
    get_contacts = observer.manager.get_contacts
    observer.manager.get_contacts = lambda: None
    observer.capture_pre_step()

    observer.sample(0.10)

    assert detector.sample.time_s == pytest.approx(0.0)
    assert observer.history._states.get(0, []) == []
    observer.manager.get_contacts = get_contacts


def test_history_window_includes_point_two_five_boundary() -> None:
    observer = _observer(recorder=True)
    _without_rows(observer, (0.0,))
    _sample(observer, 0.02, closing=0.20)

    _with_row(observer)
    _sample(observer, 0.25, load=1.0)

    sample = observer.detectors[(0, PAIR[0])].sample
    assert sample.closing_speed_m_s == pytest.approx(0.20)
