"""Fake-based automatic-contact environment and collection wiring tests."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts.collect_loop import CollectionRun
from sensetwin.envs.env import ManagerTaskEnv
from sensetwin.envs.sensed import read_sensed
from sensetwin.envs.sim2real_bench.benchmark_lifecycle import _LifecycleMixin
from sensetwin.sim.backends import ManagerBasedRLEnvWarp
from sensetwin.sim.backends.newton_contact_snapshot_records import (
    ControlContactBatch,
)


class _ConcreteManagerTaskEnv(ManagerTaskEnv):

    def success_check(self, state):
        return None


class FakeRecorder:
    instances = []

    def __init__(self, summary_capacity=4096, impact_run_capacity=4096,
                 *, capture_substeps=False, substep_force_capacity=262144):
        self.summary_capacity = summary_capacity
        self.impact_run_capacity = impact_run_capacity
        self.resets, self.closed, self.reads = 0, False, []
        self.__class__.instances.append(self)

    def bind_ready(self): return True

    def read(self, manager, time_s, duration_s):
        self.reads.append((manager, time_s, duration_s))
        return ControlContactBatch(
            sample_index=0, capture_sequence=0, time_s=time_s,
            duration_s=duration_s, contacts=(), contact_body_poses=(),
            event_body_poses=(), shape_labels=("a", "ground"),
            body_labels=("body",), shape_body=(0, -1),
            shape_world=(0, -1), body_world=(0,),
            pair_summaries=(), pair_impact_runs=())

    def reset(self): self.resets += 1

    def close(self): self.closed = True


def _contact_cfg():
    return SimpleNamespace(
        shape_members={"a": "A"}, body_members={"body": "A"},
        external_shapes=("ground",), ignored_shapes=(),
        external_radii_m={"ground": 0.5}, body_to_member={"A": {}})

def _cfg(enabled):
    sensors = SimpleNamespace(
        automatic_contacts=_contact_cfg() if enabled else None,
        isp_requested=lambda: False)
    return SimpleNamespace(sensors=sensors,
                           sim=SimpleNamespace(dt=0.02), decimation=2)


def _body_state():
    return SimpleNamespace(
        body_q=((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),),
        body_qd=((0.0, 0.0, 0.0, 0.0, 0.0, 0.0),))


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


def test_enabled_env_installs_the_contact_capture_manager(monkeypatch):
    configured = []
    monkeypatch.setattr(
        "sensetwin.sim.backends.newton_contact_force.configure",
        lambda physics: configured.append(physics) or physics)
    _patch_super(monkeypatch, [])
    cfg = _cfg(True)
    cfg.sim.physics = object()
    cfg.sensors.automatic_contacts.summary_capacity = 23
    cfg.sensors.automatic_contacts.impact_run_capacity = 17
    _ConcreteManagerTaskEnv(cfg)
    assert configured == [cfg.sim.physics]
    assert FakeRecorder.instances[-1].summary_capacity == 23
    assert FakeRecorder.instances[-1].impact_run_capacity == 17


def test_disabled_env_never_constructs_recorder(monkeypatch):

    def refused():
        raise AssertionError("disabled recorder was constructed")
    monkeypatch.setattr(
        "sensetwin.sim.backends.newton_contact_snapshot.LatestContactRecorder",
        refused)
    _patch_super(monkeypatch, [])
    env = _ConcreteManagerTaskEnv(_cfg(False))
    assert env._automatic_contact_runtime is None
    assert env.capture_automatic_contacts(0.0, 0.02) is None


def test_recorder_precedes_super_and_env_methods_delegate(monkeypatch):
    events = []
    _patch_super(monkeypatch, events)
    monkeypatch.setattr(
        "sensetwin.envs.sensed.simulation_time", lambda _: 0.04)
    env = _ConcreteManagerTaskEnv(_cfg(True))
    assert events == ["recorder", "super"]
    assert env._automatic_contact_recorder.resets == 1
    env.sim = SimpleNamespace(
        physics_manager=SimpleNamespace(get_state_0=_body_state))
    env.capture_automatic_contacts()
    _, time_s, duration = env._automatic_contact_recorder.reads[0]
    assert (time_s, duration) == (0.04, 0.04)
    saved = []
    monkeypatch.setattr(env._automatic_contact_runtime, "save", saved.append)
    env.save_automatic_contacts("contacts.npz")
    assert saved == ["contacts.npz"]
    monkeypatch.setattr(ManagerBasedRLEnvWarp, "reset",
                        lambda self, *args, **kwargs: "reset")
    assert env.reset() == "reset"
    assert env._automatic_contact_runtime.batches == ()
    monkeypatch.setattr(ManagerBasedRLEnvWarp, "close", lambda self: None)
    env.close()
    assert env._automatic_contact_recorder.closed
    assert env._automatic_contact_runtime is None


def test_failed_super_initialization_closes_recorder(monkeypatch):
    _patch_super(monkeypatch, [])

    def fail(env, cfg, render_mode=None, **kwargs):
        raise RuntimeError("build failed")
    monkeypatch.setattr(ManagerBasedRLEnvWarp, "__init__", fail)
    with pytest.raises(RuntimeError, match="build failed"):
        _ConcreteManagerTaskEnv(_cfg(True))
    assert FakeRecorder.instances[-1].closed


def test_reset_during_construction_does_not_touch_unbuilt_runtime(monkeypatch):

    def initialize(env, cfg, render_mode=None, **kwargs):
        env.reset()
    _patch_super(monkeypatch, [])
    monkeypatch.setattr(ManagerBasedRLEnvWarp, "__init__", initialize)
    monkeypatch.setattr(ManagerBasedRLEnvWarp, "reset", lambda self: None)
    env = _ConcreteManagerTaskEnv(_cfg(True))
    assert env._automatic_contact_runtime is not None


def _sensed_env(calls):
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(bind="", pos=(0.0, 0.0, 0.0),
                             rot=(0.0, 0.0, 0.0, 1.0)),
        set_pose_w=lambda pose: None, pose_w=lambda: None,
        ingest=lambda *args: calls.append(("ingest", args[0])),
        frames_mel=lambda: None)
    sensors = SimpleNamespace(
        modalities=("rgb",), resolved_mounts=lambda: (), observe=(),
        record_samples=False, tactile_observe=(), audio_observe=("mic",))
    return SimpleNamespace(
        cfg=SimpleNamespace(sensors=sensors,
                            sim=SimpleNamespace(dt=0.02), decimation=2),
        scene={"audio_mic": sensor},
        sim=SimpleNamespace(get_physics_step_count=lambda: 2), num_envs=1,
        capture_automatic_contacts=lambda now, duration: calls.append(
            ("capture", now, duration)))


def test_sensed_audio_uses_solved_batch_without_redraining():
    calls = []
    env = _sensed_env(calls)
    live = SimpleNamespace(
        observer=SimpleNamespace(mics=[SimpleNamespace(id="mic")]),
        advance=lambda item: calls.append(("render", item)))
    env._automatic_contact_runtime = SimpleNamespace(
        live_audio=live, live_batch=lambda: "solved")
    read_sensed(env, {"audio:mic": {
        "modality": "audio_mel", "source": "mic"}})
    assert calls == [("render", "solved")]


def _bench(runtime):
    bench = _LifecycleMixin()
    bench._automatic_contact_runtime = runtime
    bench.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.02), decimation=2)
    bench.sim = SimpleNamespace(get_physics_step_count=lambda: 5,
                                physics_manager=object())
    bench.scene = SimpleNamespace(write_data_to_sim=lambda: None)
    bench._advance_physics = lambda steps, render, sample_contacts: None
    bench._episodes = []
    bench._read_contact_peaks = lambda: None
    bench._last_pair_forces, bench._last_pad_forces = {}, {}
    return bench


def test_bench_advance_captures_without_audio_read():
    calls = []
    runtime = SimpleNamespace(capture=lambda *args: calls.append(args))
    bench = _bench(runtime)
    bench.advance()
    manager, time_s, duration = calls[0]
    assert manager is bench.sim.physics_manager
    assert (time_s, duration) == pytest.approx((0.1, 0.04))
    assert len(calls) == 1


def test_bench_reset_and_close_release_runtime():
    calls = []
    runtime = SimpleNamespace(
        capture=lambda *args: None, reset=lambda: calls.append("reset"),
        close=lambda: calls.append("close"))
    bench = _bench(runtime)
    bench._reset_automatic_contacts()
    bench._episodes = []
    bench.sim.clear_instance = lambda: calls.append("sim")
    bench.close()
    assert calls == ["reset", "close", "sim"]
    assert bench._automatic_contact_runtime is None


def test_bench_disabled_methods_are_noops():
    bench = _bench(None)
    assert bench.capture_automatic_contacts() is None
    assert bench.save_automatic_contacts("unused.npz") is None
    assert bench._reset_automatic_contacts() is None


def _collection(enabled, *, audio=False):
    saved = []
    cfg = SimpleNamespace(sensors=SimpleNamespace(
        automatic_contacts=_contact_cfg() if enabled else None,
        audio_observe=("mic",) if audio else ()))
    setup = SimpleNamespace(
        cfg=cfg, paths=SimpleNamespace(audio=Path("audio")),
        env=SimpleNamespace(save_automatic_contacts=saved.append),
        args=SimpleNamespace(no_audio=not audio, task="task"),
        fps=10.0, target_eps=1, num_envs=1)
    session = SimpleNamespace(ep0_scene_frames=[None], ep0_driver_saved=False)
    return CollectionRun(setup, session), saved

@pytest.mark.parametrize("enabled", [False, True])

def test_collection_sidecar_is_enabled_and_first_wave_only(enabled):
    run, saved = _collection(enabled)
    run._save_driver()
    assert saved == ([Path("audio/automatic_contacts.npz")] if enabled else [])
    run.wave_index = 1
    run._save_driver()
    assert len(saved) == int(enabled)


def test_collection_keeps_aggregate_driver_semantics(monkeypatch):
    run, saved = _collection(True, audio=True)
    driver = []
    sensor = SimpleNamespace(
        save_contact_driver=lambda *args, **kw: driver.append((args, kw)),
        set_trace_intent=lambda *args, **kw: None)
    monkeypatch.setattr(CollectionRun, "_audio_sensor", lambda self: sensor)
    run._save_driver()
    assert len(saved) == len(driver) == 1
    assert run.session.ep0_driver_saved
    assert driver[0][0][0] == Path("audio/contact_driver.npz")
