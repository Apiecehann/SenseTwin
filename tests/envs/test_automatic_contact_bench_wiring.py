"""Fake-based Bench construction and control-boundary contact wiring tests."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from sensetwin.envs.env import ManagerTaskEnv
from sensetwin.envs.sim2real_bench import benchmark_env
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.benchmark_lifecycle import _LifecycleMixin
from sensetwin.sim.backends import ManagerBasedRLEnvWarp, newton_contact_force


class _ConcreteManagerTaskEnv(ManagerTaskEnv):
    def success_check(self, state):
        return None


@dataclass(frozen=True)
class _Batch:
    time_s: float
    sample_index: int = 0
    capture_sequence: int = 0
    duration_s: float = 0.02
    contacts: tuple = ()
    contact_body_poses: tuple = ()
    event_body_poses: tuple = ()
    shape_labels: tuple = ("a", "ground")
    body_labels: tuple = ("body",)
    shape_body: tuple = (0, -1)
    shape_world: tuple = (0, -1)
    body_world: tuple = (0,)
    pair_summaries: tuple = ()
    pair_impact_runs: tuple = ()
    member_motion: object = None
    dropped_samples: int = 0


class FakeRecorder:
    instances = []

    def __init__(self, summary_capacity=4096, impact_run_capacity=4096,
                 *, capture_substeps=False, substep_force_capacity=262144):
        self.summary_capacity = summary_capacity
        self.impact_run_capacity = impact_run_capacity
        self.resets, self.closed, self.reads = 0, False, []
        self.__class__.instances.append(self)

    def bind_ready(self):
        return True

    def read(self, manager, time_s, duration_s):
        self.reads.append((manager, time_s, duration_s))
        return _Batch(time_s)

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed = True


def _contact_cfg():
    return SimpleNamespace(
        shape_members={"a": "A"}, body_members={"body": "A"},
        external_shapes=("ground",), ignored_shapes=(),
        external_radii_m={"ground": 0.5}, body_to_member={"A": {}})


def _body_state():
    return SimpleNamespace(
        body_q=((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),),
        body_qd=((0.0, 0.0, 0.0, 0.0, 0.0, 0.0),))


def _cfg(enabled):
    sensors = SimpleNamespace(
        automatic_contacts=_contact_cfg() if enabled else None,
        isp_requested=lambda: False)
    return SimpleNamespace(
        sensors=sensors, sim=SimpleNamespace(dt=0.02), decimation=2)


def _patch_recorder(monkeypatch, events=None):
    original = FakeRecorder.__init__

    def record(recorder, *args, **kwargs):
        original(recorder, *args, **kwargs)
        if events is not None:
            events.append("recorder")

    monkeypatch.setattr(FakeRecorder, "__init__", record)
    monkeypatch.setattr(
        "sensetwin.sim.backends.newton_contact_snapshot.LatestContactRecorder",
        FakeRecorder)


def _patch_super(monkeypatch, events):
    def initialize(env, cfg, render_mode=None, **kwargs):
        env.cfg = cfg
        events.append("super")

    monkeypatch.setattr(ManagerBasedRLEnvWarp, "__init__", initialize)
    monkeypatch.setattr(ManagerTaskEnv, "_validate_spec_against_runtime",
                        lambda self: None)
    monkeypatch.setattr("sensetwin.sim.preflight.preflight_launch",
                        lambda *args, **kwargs: object())
    monkeypatch.setattr("sensetwin.sim.upstream.register_warp_roots",
                        lambda *args: None)
    _patch_recorder(monkeypatch, events)


def test_manager_step_captures_without_audio_and_deduplicates(monkeypatch):
    class MemorySpool:
        def __init__(self):
            self.records = []

        def append(self, record):
            self.records.append(record)

        def close(self):
            pass

    spool = MemorySpool()
    monkeypatch.setattr(
        "sensetwin.runtime.telemetry.framed.BinaryChunkSpool",
        lambda *args, **kwargs: spool)
    events = []
    _patch_super(monkeypatch, events)
    env = _ConcreteManagerTaskEnv(_cfg(True))
    events.clear()
    env.sim = SimpleNamespace(
        physics_manager=SimpleNamespace(get_state_0=_body_state),
        get_physics_step_count=lambda: 2)
    capture = env._automatic_contact_runtime.capture

    def record(*args):
        events.append("capture")
        return capture(*args)

    def step(self, action):
        events.append("step")
        return "result"

    monkeypatch.setattr(env._automatic_contact_runtime, "capture", record)
    monkeypatch.setattr(ManagerBasedRLEnvWarp, "step", step)
    assert env.step(object()) == "result"
    env.capture_automatic_contacts()
    assert events == ["step", "capture", "capture"]
    assert len(env._automatic_contact_recorder.reads) == 1


def test_manager_env_injects_neutral_record_factory(monkeypatch):
    _patch_super(monkeypatch, [])
    env = _ConcreteManagerTaskEnv(_cfg(True))
    runtime = env._automatic_contact_runtime
    record = runtime._record_factory(
        "automatic_contact.batch", {"time_s": 0.02}, seq=0)
    assert (record.kind, record.name, record.seq) == (
        "event", "automatic_contact.batch", 0)
    assert dict(record.fields) == {"time_s": 0.02}
    env._automatic_contact_recorder.close()


def _bench(runtime):
    bench = _LifecycleMixin()
    bench._automatic_contact_runtime = runtime
    bench.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.02), decimation=2)
    bench.sim = SimpleNamespace(
        get_physics_step_count=lambda: 5,
        physics_manager=SimpleNamespace(get_state_0=_body_state))
    bench.scene = SimpleNamespace(write_data_to_sim=lambda: None)
    bench._advance_physics = lambda steps, render, sample_contacts: None
    bench._episodes = []
    bench._read_contact_peaks = lambda: None
    bench._last_pair_forces, bench._last_pad_forces = {}, {}
    return bench


def test_bench_advance_captures_without_audio_read():
    calls = []
    bench = _bench(SimpleNamespace(capture=lambda *args: calls.append(args)))
    starts = []
    bench._automatic_contact_recorder = SimpleNamespace(
        capture_substeps=True,
        seek_acoustic_clock=lambda t, i: starts.append(t))
    clock = iter([3, 5, 5, 7])
    bench.sim.get_physics_step_count = lambda: next(clock)
    bench.advance()
    bench.advance()
    assert starts == pytest.approx([0.06, 0.10])
    manager, time_s, duration = calls[0]
    assert manager is bench.sim.physics_manager
    assert (time_s, duration) == pytest.approx((0.1, 0.04))
    assert calls[1][1:] == pytest.approx((0.14, 0.04))


def test_bench_repeated_capture_does_not_drain_twice():
    from sensetwin.sensors.audio.automatic_contact_runtime import (
        AutomaticContactRuntime,
    )
    recorder = FakeRecorder()
    bench = _bench(AutomaticContactRuntime(_contact_cfg(), recorder))
    bench.advance()
    bench.capture_automatic_contacts()
    assert len(recorder.reads) == 1


def _patch_bench(monkeypatch, events, *, fail=False):
    cfg = SimpleNamespace(
        sensors=SimpleNamespace(automatic_contacts=_contact_cfg()),
        sim=SimpleNamespace(physics=object(), device="cpu"),
        scene=SimpleNamespace(num_envs=1), benchmark_variant_id=0)

    def build(task, passed):
        events.append("build")
        if fail:
            raise RuntimeError("build failed")
        return SimpleNamespace(physics_manager=object()), object(), object()

    patches = (
        (benchmark_env, "task_from_cfg", lambda cfg: object()),
        (benchmark_env, "build_benchmark_scene", build),
        (benchmark_env, "BenchmarkObservationManager", lambda *args: object()),
        (benchmark_env, "benchmark_spec", lambda *args, **kw: object()),
        (benchmark_env, "EpisodeState", lambda *args: object()),
        (BenchmarkEnv, "_dimensions", lambda self: (1, 1)),
        (BenchmarkEnv, "_episode_state", lambda self, i: (None, None)),
        (BenchmarkEnv, "_make_pair_monitors", lambda self: {}),
        (BenchmarkEnv, "_make_visual_tactile", lambda self: None),
        (BenchmarkEnv, "_make_pad_monitors", lambda self: {}),
    )
    monkeypatch.setattr("sensetwin.sim.preflight.preflight_launch",
                        lambda *args: object())
    for owner, name, value in patches:
        monkeypatch.setattr(owner, name, value)
    _patch_recorder(monkeypatch, events)
    return cfg


def test_bench_configures_production_hook_before_scene(monkeypatch):
    events = []
    cfg = _patch_bench(monkeypatch, events)
    cfg.sensors.automatic_contacts.summary_capacity = 17
    cfg.sensors.automatic_contacts.impact_run_capacity = 9
    configured = object()

    def configure(physics):
        events.append("configure")
        return configured

    monkeypatch.setattr(
        "sensetwin.sim.backends.newton_contact_force.configure", configure)
    BenchmarkEnv(cfg)
    assert events == ["configure", "recorder", "build"]
    assert cfg.sim.physics is configured
    assert FakeRecorder.instances[-1].summary_capacity == 17
    assert FakeRecorder.instances[-1].impact_run_capacity == 9


def test_bench_failed_build_closes_recorder(monkeypatch):
    events = []
    cfg = _patch_bench(monkeypatch, events, fail=True)
    monkeypatch.setattr(
        "sensetwin.sim.backends.newton_contact_force.configure",
        lambda physics: physics)
    with pytest.raises(RuntimeError, match="build failed"):
        BenchmarkEnv(cfg)
    assert FakeRecorder.instances[-1].closed


def test_configure_preserves_snapshot_capable_specialized_manager(monkeypatch):
    class Specialized:
        @classmethod
        def _after_coupled_step(cls, state_in, state_out, dt):
            from sensetwin.sim.backends.newton_contact_snapshot import (
                capture_solved_contacts,
            )
            capture_solved_contacts(state_in, dt)

    monkeypatch.setattr(
        newton_contact_force, "import_module",
        lambda name: SimpleNamespace(Specialized=Specialized))
    physics = SimpleNamespace(solver_cfg=SimpleNamespace(
        class_type="fake:Specialized"))
    assert newton_contact_force.configure(physics) is physics
