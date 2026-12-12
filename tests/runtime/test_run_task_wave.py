"""Run-task wave hook ordering and episode finalization regressions."""

from __future__ import annotations

from types import SimpleNamespace

from sensetwin.runs import EpisodeRecord, MetricsRecorder
from sensetwin.runtime.runner import run_task_wave
from sensetwin.runtime.runner.run_task_episode import (
    EpisodeFinalizer,
    report_run,
)
from sensetwin.runtime.trials import TrialPlan


def _finished(env_id=0, steps=3):
    return {
        "env_id": env_id,
        "steps": steps,
        "total_return": 1.5,
        "success": True,
        "first_success_step": 2,
        "terminated": True,
        "truncated": False,
    }


class _Run:
    path = "run"

    def __init__(self, events):
        self.events = events
        self.written = {}
        self.closed = None

    def append_metrics(self, payload):
        self.events.append("metrics")

    def write_json(self, name, payload):
        self.written[name] = payload

    def close(self, payload):
        self.closed = payload


class _Exporter:
    def __init__(self, events, length=3):
        self.events = events
        self.length = length
        self.closed = None

    def before_step(self, _env):
        self.events.append("before")

    def after_step(self, _env, _actions):
        self.events.append("after")

    def discard(self, env_id):
        self.events.append(f"discard:{env_id}")

    def close(self, env_id, *, success, extra):
        self.events.append("close")
        self.closed = (env_id, success, extra)
        return SimpleNamespace(length=self.length)


class _Recorder(MetricsRecorder):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def add(self, record):
        self.events.append("record")
        super().add(record)


class _Audio:
    def __init__(self, events):
        self.events = events

    def start_episode(self, seed):
        self.events.append(f"audio:start:{seed}")

    def capture_step(self):
        self.events.append("audio:capture")

    def finish_episode(self, steps):
        self.events.append(f"audio:finish:{steps}")


class _Controller:
    def __init__(self, events, per_environment=False):
        self.events = events
        self.resets_per_environment = per_environment
        self.last_phase = "test"

    def act(self, _env):
        self.events.append("action")
        return 7

    def reset(self, env_ids=None):
        self.events.append(f"reset:{env_ids}")


class _Recording:
    frame_env_ids = [0]
    schema = SimpleNamespace(sensors=("state",))

    def __init__(self, events):
        self.events = events

    def log_sensed(self, _payload):
        self.events.append("sensed")

    def log_cameras(self, frames, *, env_ids):
        assert frames == {"camera": 1, "pad": 1}
        assert env_ids == [0]
        self.events.append("cameras")

    def log_diagnostics(self, _payload):
        self.events.append("diagnostics")


class _Env:
    def __init__(self, events):
        self.events = events
        self.calls = 0
        self.cfg = SimpleNamespace(
            sim=SimpleNamespace(dt=0.02), decimation=2)

    def reset(self, *, seed, env_ids):
        assert seed == 10 and env_ids == [0]
        self.events.append("reset")

    def step(self, action):
        assert action == 7
        self.calls += 1
        self.events.append("step")

    def drain_episodes(self):
        self.events.append("drain")
        return [_finished()] if self.calls else []


class _Analysis:
    def __init__(self, events):
        self.events = events

    def read(self):
        self.events.append("diagnostics:read")
        return {"force": 1.0}


def _finalizer(events, *, audio=True, per_environment=True, length=3):
    controller = _Controller(events, per_environment)
    exporter = _Exporter(events, length)
    recorder = _Recorder(events)
    run = _Run(events)
    trials = TrialPlan(10, trials=1)
    trials.wave(1)
    return EpisodeFinalizer(
        controller=controller,
        exporter=exporter,
        trials=trials,
        recorder=recorder,
        run=run,
        args=SimpleNamespace(print_every=1),
        audio=_Audio(events) if audio else None,
        running={0: 0},
    )


def test_wave_preserves_step_recording_and_audio_hook_order(
    monkeypatch, capsys,
):
    events = []
    audio = _Audio(events)
    monkeypatch.setattr(
        run_task_wave, "open_run_task_audio", lambda *_args: audio)
    monkeypatch.setattr(
        run_task_wave, "read_sensed",
        lambda *_args: events.append("sensed:read") or {"state": 1},
    )
    sensors = {
        "camera": (
            lambda _sensor, env_ids: events.append("camera:read") or 1,
            object(), "camera",
        ),
        "pad": (
            lambda _sensor: events.append("pad:read")
            or events.count("pad:read"),
            object(), "pad",
        ),
    }

    result = run_task_wave.run_waves(
        _Controller(events),
        SimpleNamespace(num_envs=1, max_steps=5, print_every=1),
        TrialPlan(10, trials=1),
        _Env(events),
        _Exporter(events),
        sensors,
        _Recording(events),
        _Analysis(events),
        MetricsRecorder(),
        _Run(events),
    )

    assert result[:1] == (1,)
    assert result[2:] == (1, 0)
    assert events == [
        "pad:read", "discard:0", "reset", "drain", "audio:start:10",
        "action", "before", "camera:read", "sensed:read", "step",
        "audio:capture", "after", "sensed", "pad:read", "cameras",
        "diagnostics:read", "diagnostics", "drain", "audio:finish:3",
        "close", "metrics",
    ]
    assert "episode    1 env=  0 steps=   3" in capsys.readouterr().out


def test_assigned_episode_finalizes_audio_before_recording_then_resets():
    events = []
    finalizer = _finalizer(events)
    finished = _finished()

    finalizer.finish_episodes([finished])

    assert events == [
        "audio:finish:3", "close", "record", "metrics", "reset:[0]",
    ]
    assert finalizer.running == {}
    assert finalizer.off_trial == 0
    assert finalizer.trials.complete
    env_id, success, extra = finalizer.exporter.closed
    assert env_id == 0 and success is True
    assert extra == {
        "steps": 3, "total_return": 1.5, "first_success_step": 2,
        "terminated": True, "truncated": False, "trial": 0, "seed": 10,
    }
    assert finalizer.recorder.records[0].to_json_dict()["seed"] == 10


def test_unassigned_episode_is_discarded_without_audio_or_metrics():
    events = []
    finalizer = _finalizer(events, audio=False)

    finalizer.finish_episodes([_finished(env_id=1)])

    assert events == ["discard:1", "reset:[1]"]
    assert finalizer.off_trial == 1
    assert finalizer.recorder.records == []


def test_recording_length_mismatch_warns_but_keeps_metrics(capsys):
    events = []
    finalizer = _finalizer(events, audio=False, length=2)

    finalizer.finish_episodes([_finished()])

    assert finalizer.recorder.records[0].steps == 3
    assert "recorded 2 steps but the episode counted 3" in (
        capsys.readouterr().err)


def test_report_run_preserves_summary_payload_and_console_lines(capsys):
    events = []
    run = _Run(events)
    recorder = MetricsRecorder()
    recorder.add(EpisodeRecord(0, 1, 3, 1.5, True))
    trials = TrialPlan(10, trials=1)
    trials.wave(1)
    trials.report(0, True)

    report_run(recorder, 10, 0.25, "zero", "task", trials, 1, 2, run)

    assert run.closed["steps_per_s"] == 40.0
    assert run.closed["complete"] is True
    assert run.closed["waves"] == 1
    assert run.closed["off_trial_episodes"] == 2
    output = capsys.readouterr().out
    assert "[run] 10 steps in 0.2s (40.0 steps/s)" in output
    assert "episodes=1 success=1" in output
    assert "dropped 2 episode(s)" in output
