"""CPU contracts for the first supplied contact-audio baseline."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import audio_contact_samples
from sensetwin.envs.sim2real_bench.audio_contact_samples import (
    ContactAudioObserver,
)
from sensetwin.envs.sim2real_bench.audio_impact import ContactImpactDetector

PAIR = ("pair", ("A",), ("B",))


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
        self.contacts = SimpleNamespace(
            rigid_contact_shape0=2 * indices,
            rigid_contact_shape1=2 * indices + 1,
            rigid_contact_point0=np.zeros((worlds, 3)),
            rigid_contact_point1=np.zeros((worlds, 3)),
            rigid_contact_normal=np.tile((1.0, 0.0, 0.0), (worlds, 1)),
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


class _RecordingDetector(ContactImpactDetector):
    def __init__(self) -> None:
        super().__init__()
        self.sample = None

    def observe(self, sample):
        self.sample = sample
        return super().observe(sample)


def _observer(worlds: int = 1) -> ContactAudioObserver:
    observer = ContactAudioObserver(_Manager(worlds), [PAIR], worlds)
    observer.detector_type = _RecordingDetector
    return observer


def _sample(observer, time_s: float, world: int = 0, *, occupied: bool = True,
            load: float = 5.0, closing: float = 0.30,
            slip: float = 0.04) -> None:
    manager = observer.manager
    manager.contacts.force[world, :] = 0.0
    manager.contacts.force[world, 0] = load if occupied else 0.0
    count = int(occupied) * observer.num_envs
    manager.contacts.rigid_contact_count[0] = count
    manager.state.body_qd[2 * world, :] = 0.0
    manager.state.body_qd[2 * world, :2] = (closing, slip)
    observer.capture_pre_step()
    observer.sample(time_s, world=world)


def _last_sample(observer, world: int = 0):
    return observer.detectors[(world, PAIR[0])].sample


def _baseline_worlds(observer) -> None:
    for world in (0, 1):
        _sample(observer, 0.0, world, load=5.0, closing=0.30)
        assert observer.drain(world)[0] == []
        assert _last_sample(observer, world).closing_speed_m_s == 0.0
        assert observer.history._states.get(world, []) == []


def _quiet_worlds(observer, times) -> None:
    for time_s in times:
        for world in (0, 1):
            _sample(observer, time_s, world, occupied=False, closing=0.0)


def _impact_worlds_after_baseline(observer) -> None:
    _quiet_worlds(observer, (0.02, 0.04, 0.06, 0.08))
    for world in (0, 1):
        _sample(observer, 0.10, world, occupied=False, closing=0.08)
        _sample(observer, 0.12, world, load=1.0, closing=0.08)


def test_initial_occupied_sample_has_zero_closing_and_measured_slip() -> None:
    observer = _observer()

    _sample(observer, 0.0, load=5.0, closing=0.30, slip=0.04)
    events, activity = observer.drain(0)

    sample = _last_sample(observer)
    assert sample.occupied is True
    assert sample.force_n == pytest.approx(5.0)
    assert sample.closing_speed_m_s == pytest.approx(0.0)
    assert sample.slip_speed_m_s == pytest.approx(0.04)
    assert activity == pytest.approx(0.04 / 0.15)
    assert events == []
    assert observer.history._states.get(0, []) == []


def test_initial_occupied_baseline_allows_later_rearmed_impact() -> None:
    observer = _observer()
    _sample(observer, 0.0, load=5.0, closing=0.30)
    for time_s in (0.02, 0.04, 0.06, 0.08):
        _sample(observer, time_s, occupied=False, closing=0.0, slip=0.0)
    _sample(observer, 0.10, occupied=False, closing=0.08, slip=0.0)
    _sample(observer, 0.12, load=1.0, closing=0.08, slip=0.0)

    events, _activity = observer.drain(0)

    assert [event.time_s for event in events] == [0.12]
    assert events[0].closing_speed_m_s == pytest.approx(0.08)


def test_initial_no_row_still_consumes_baseline_before_new_impact() -> None:
    observer = _observer()
    _sample(observer, 0.0, occupied=False, closing=0.0, slip=0.0)
    _sample(observer, 0.02, occupied=False, closing=0.08, slip=0.0)
    _sample(observer, 0.04, load=1.0, closing=0.08, slip=0.0)

    events, _activity = observer.drain(0)

    assert [event.time_s for event in events] == [0.04]
    assert len(observer.history._states[0]) == 2


def test_each_world_consumes_an_independent_initial_baseline() -> None:
    observer = _observer(worlds=2)
    _baseline_worlds(observer)
    _impact_worlds_after_baseline(observer)

    for world in (0, 1):
        assert [event.time_s for event in observer.drain(world)[0]] == [0.12]


def test_partial_reset_rearms_only_selected_world_baseline() -> None:
    observer = _observer(worlds=2)
    for world in (0, 1):
        _sample(observer, 0.0, world, load=5.0, closing=0.30)
    observer.reset([0])

    _sample(observer, 0.02, 0, load=5.0, closing=0.30)
    _sample(observer, 0.02, 1, load=0.0, closing=0.08)

    assert _last_sample(observer, 0).closing_speed_m_s == 0.0
    assert _last_sample(observer, 1).closing_speed_m_s == pytest.approx(0.08)
    assert observer.history._states.get(0, []) == []
    assert len(observer.history._states[1]) == 1


def test_missing_arrays_do_not_consume_initial_baseline(monkeypatch) -> None:
    observer = _observer()
    observer.capture_pre_step()
    contact_arrays = audio_contact_samples.contact_arrays
    monkeypatch.setattr(
        audio_contact_samples, "contact_arrays", lambda _: None,
    )

    observer.sample(0.0)
    assert observer.detectors == {}
    assert observer._baseline_times == {}

    monkeypatch.setattr(
        audio_contact_samples, "contact_arrays", contact_arrays,
    )
    _sample(observer, 0.02, occupied=False, closing=0.08, slip=0.0)
    _sample(observer, 0.04, load=1.0, closing=0.08, slip=0.0)

    assert observer._baseline_times == {0: 0.02}
    assert len(observer.history._states[0]) == 1
    assert [event.time_s for event in observer.drain(0)[0]] == [0.04]
