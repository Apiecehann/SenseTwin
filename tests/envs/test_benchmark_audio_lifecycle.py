"""CPU contracts for episode-relative Bench contact-audio sampling."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.sim2real_bench import audio_contact_samples, audio_lifecycle
from sensetwin.envs.sim2real_bench.benchmark_lifecycle import _LifecycleMixin


class _Sim:
    def __init__(self) -> None:
        self.steps = 0
        self.physics_manager = object()

    def step(self, *, render: bool) -> None:
        self.steps += 1

    def get_physics_step_count(self) -> int:
        return self.steps


class _Scene:
    def write_data_to_sim(self) -> None:
        pass

    def update(self, dt: float) -> None:
        pass


class _Observer:
    def __init__(self, num_envs: int) -> None:
        self.samples: list[tuple[int, float]] = []
        self.resets: list[tuple[int, ...]] = []
        self.events = {world: [] for world in range(num_envs)}
        self.activities = {world: 0.0 for world in range(num_envs)}

    def capture_pre_step(self) -> None:
        pass

    def sample(self, time_s: float, world: int = 0) -> None:
        self.samples.append((world, time_s))

    def reset(self, env_ids=None) -> None:
        worlds = tuple(self.events if env_ids is None else env_ids)
        self.resets.append(worlds)
        for world in worlds:
            self.events[world] = []
            self.activities[world] = 0.0

    def drain(self, env_id: int = 0) -> tuple[list, float]:
        events = self.events[env_id]
        activity = self.activities[env_id]
        self.events[env_id] = []
        self.activities[env_id] = 0.0
        return events, activity


class _Env(_LifecycleMixin):
    def __init__(self, num_envs: int = 1) -> None:
        self.num_envs = num_envs
        self.device = "cpu"
        self.sim = _Sim()
        self.scene = _Scene()
        self.servo = object()
        self.task = SimpleNamespace(sample_episode=None, contact_pairs=[])
        self.variant_id = 0
        self.cfg = SimpleNamespace(
            sim=SimpleNamespace(dt=0.02), decimation=3,
        )
        self.pair_monitors = {}
        self.pad_monitors = {}
        self._last_pair_forces = {}
        self._last_pad_forces = {}
        self._episodes = [None] * num_envs

    def context(self, env_id: int):
        return self._episodes[env_id].context

    def _write_reset(self, ids: torch.Tensor) -> None:
        pass

    def _simulate_reset(self) -> None:
        pass

    def _reset_sensors(self, ids: torch.Tensor) -> None:
        pass


def _install_observer_factory(monkeypatch) -> list[_Observer]:
    observers: list[_Observer] = []

    def factory(manager, pairs, num_envs):
        observer = _Observer(num_envs)
        observers.append(observer)
        return observer

    monkeypatch.setattr(audio_lifecycle, "ContactAudioObserver", factory)
    return observers


def _sample_times(observer: _Observer, world: int = 0) -> list[float]:
    return [time_s for env_id, time_s in observer.samples if env_id == world]


def test_settle_then_enable_uses_episode_substep_clock(monkeypatch) -> None:
    observers = _install_observer_factory(monkeypatch)
    env = _Env()
    env.reset()
    env.settle(8)
    assert env.sim.steps == 8
    assert observers == []

    env.enable_contact_audio()
    env.advance()
    assert _sample_times(observers[0]) == pytest.approx([0.0, 0.02, 0.04])

    env.context(0).time_s = 0.06
    env.advance()
    assert _sample_times(observers[0]) == pytest.approx(
        [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]
    )


def test_each_world_uses_its_own_episode_context(monkeypatch) -> None:
    observers = _install_observer_factory(monkeypatch)
    env = _Env(num_envs=2)
    env.reset()
    env.context(1).time_s = 0.25
    env.enable_contact_audio()

    env.advance()

    assert _sample_times(observers[0], world=0) == pytest.approx(
        [0.0, 0.02, 0.04]
    )
    assert _sample_times(observers[0], world=1) == pytest.approx(
        [0.25, 0.27, 0.29]
    )


def test_full_reset_drops_old_observer_state(monkeypatch) -> None:
    observers = _install_observer_factory(monkeypatch)
    env = _Env()
    env.reset()
    env.enable_contact_audio()
    old = observers[0]
    old.events[0] = ["old impact"]
    old.activities[0] = 0.75

    env.reset()
    assert env._contact_audio_observer is None
    assert old.resets == [(0,)]

    env.enable_contact_audio()
    assert observers[1] is not old
    assert env.drain_contact_audio() == ([], 0.0)


def test_partial_reset_clears_only_selected_world(monkeypatch) -> None:
    observers = _install_observer_factory(monkeypatch)
    env = _Env(num_envs=2)
    env.reset()
    env.enable_contact_audio()
    observer = observers[0]
    observer.events = {0: ["world zero"], 1: ["world one"]}
    observer.activities = {0: 0.25, 1: 0.75}

    env.reset(env_ids=[1])

    assert env._contact_audio_observer is observer
    assert observer.resets == [(1,)]
    assert env.drain_contact_audio(0) == (["world zero"], 0.25)
    assert env.drain_contact_audio(1) == ([], 0.0)


def test_sample_without_world_keeps_single_clock_api(monkeypatch) -> None:
    observer = object.__new__(audio_contact_samples.ContactAudioObserver)
    observer.num_envs = 2
    observer.manager = object()
    samples = []
    monkeypatch.setattr(observer, "_ready", lambda: True)
    monkeypatch.setattr(
        audio_contact_samples, "contact_arrays", lambda manager: {},
    )
    monkeypatch.setattr(
        observer, "_sample_world",
        lambda world, time_s, contacts: samples.append((world, time_s)),
    )

    observer.sample(1.25)
    observer.sample(2.5, world=1)

    assert samples == [(0, 1.25), (1, 1.25), (1, 2.5)]


def test_audio_and_force_peaks_share_substeps(monkeypatch):
    observers = _install_observer_factory(monkeypatch)
    env = _Env()
    forces = iter([2., 5., 1., 0., 1., 0.])
    env.pair_monitors["pair"] = SimpleNamespace(
        read=lambda: torch.tensor([next(forces)])
    )
    env._last_pair_forces["pair"] = torch.zeros(1)
    env.reset()
    env.enable_contact_audio()
    peaks = []
    ctx = env.context(0)
    ctx.on_contact_substep = lambda c, t: peaks.append(c.pair_forces["pair"])
    env.advance()
    assert env.sim.steps == 3
    assert peaks == [2., 5., 5.]
    assert _sample_times(observers[0]) == pytest.approx([0., 0.02, 0.04])
    ctx.time_s = 0.06
    env.advance()
    assert env.sim.steps == 6
    assert ctx.pair_forces["pair"] == 1.
