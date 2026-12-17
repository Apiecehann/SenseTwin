"""Nested clock and failure-cleanup contracts for bounded repetition."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_sonic_collide as benchmark
from scripts import benchmark_sonic_collide_repeat as repeating
from scripts.benchmark_sonic_collide_repeat import (
    RepeatingContacts, RepeatingObservation,
)


@dataclass(frozen=True)
class _Impact:
    sample_index: int


@dataclass(frozen=True)
class _Member:
    time_s: float


@dataclass(frozen=True)
class _Motion:
    time_s: float
    members: tuple


@dataclass(frozen=True)
class _Batch:
    sample_index: int = 0
    capture_sequence: int = 200
    time_s: float = 0.0
    duration_s: float = 1 / 30.
    pair_impact_runs: tuple = (_Impact(1),)
    member_motion: object = _Motion(0.0, (_Member(0.0),))


class _Contacts:
    path = Path("contacts.npz")
    cfg = object()
    manifest = {"first_capture_sequence": 0,
                "last_capture_sequence": 1000}

    def iter_batches(self):
        yield _Batch()
        yield _Batch(
            sample_index=1, capture_sequence=400, time_s=1 / 30.,
            member_motion=_Motion(1 / 30., (_Member(1 / 30.),)))


class _Observation:
    path = Path("observation.npz")
    scene = object()
    sample_rate = 48000.
    n_samples = 10800
    channel_count = 2
    core_s = .1
    pre_roll_s = 0.
    tail_s = 0.

    def close(self):
        pass

    def iter_windows(self):
        for start in range(0, self.n_samples, 4800):
            yield SimpleNamespace(
                start_sample=start, stop_sample=start + 4800,
                pre_roll_start_sample=start, tail_stop_sample=start + 4800,
                sample_rate=self.sample_rate, observation=object())


def test_nested_impact_and_motion_clocks_repeat_with_batch():
    contacts = RepeatingContacts(
        _Contacts(), .4, source_duration_s=.2, core_s=.1,
        pre_roll_s=0., tail_s=0.)
    batches = list(contacts.iter_batches())
    first, second = batches[1], batches[2]

    assert second.sample_index == first.sample_index + 6
    assert second.capture_sequence == first.capture_sequence + 1001
    assert second.time_s == pytest.approx(first.time_s + .2)
    assert second.pair_impact_runs[0].sample_index == 7
    assert second.member_motion.time_s == pytest.approx(.2 + 1 / 30.)
    assert second.member_motion.members[0].time_s == pytest.approx(
        .2 + 1 / 30.)


def test_observation_cores_stop_at_each_cycle_boundary(monkeypatch):
    monkeypatch.setattr(repeating, "open_observation_artifact",
                        lambda *_args, **_kwargs: _Observation())
    observation = RepeatingObservation(_Observation(), .45, .225, 2)
    windows = list(observation.iter_windows())

    assert [window.start_sample for window in windows] == [
        0, 4800, 9600, 10800, 15600, 20400]
    assert [window.stop_sample for window in windows] == [
        4800, 9600, 10800, 15600, 20400, 21600]


def test_apply_spool_is_closed_when_transformer_raises():
    closed = []
    spool = SimpleNamespace(close=lambda: closed.append(True))

    def operation(*_args, **kwargs):
        kwargs["spool_factory"]()
        raise ValueError("transform failed")

    with pytest.raises(ValueError, match="transform failed"):
        benchmark._run_apply(
            object(), Path("telemetry"), object(), lambda *_a, **_k: spool,
            object, operation)
    assert closed == [True]
