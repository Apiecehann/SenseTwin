"""Publication retries reuse the solved step and commit one frame."""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import audio_archive
from sensetwin.envs.sim2real_bench.audio_binding import BenchBinding
from sensetwin.envs.sim2real_bench.audio_preview import CausalMel, _PairSession
from sensetwin.envs.sim2real_bench.audio_replay import replay
from sensetwin.envs.sim2real_bench.benchmark_advance import ControlAdvance
from tests.envs.test_benchmark_audio_archive import _cpu_drive
from tests.envs.test_benchmark_audio_preview import _Sensor, _preview, _read
from tests.envs.test_benchmark_audio_work import _capture


def _interval(env, state, contacts):
    i = env._preview_audio.evidence.index
    env._episodes[0].context.time_s = i / 30
    env.sim.step += 1
    state.body_qd[0, 1] = 2
    contacts.force[0] = (-5, -6, 0, 0, 0, 0)
    observer = env._contact_audio_observer
    observer.capture_pre_step()
    observer.sample(i / 30, world=0)
    _capture(env, state, contacts)


def _fail_after(patch, cls, method):
    original = getattr(cls, method)

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("injected")

    patch.setattr(cls, method, fail)


def _fail_before(*args, **kwargs):
    raise RuntimeError("injected")


def _retry(env):
    calls = []
    env._sync_context_forces = lambda: calls.append("sync")
    env._post_physics = lambda: calls.append("post")
    env._last_pair_forces = env._last_pad_forces = {}
    ControlAdvance.advance(env)
    assert calls == ["sync", "post"]


def _check_pending(env, session, tail, patch, cursor):
    preview = env._preview_audio
    evidence = preview.evidence
    assert evidence.cursor is cursor and cursor.index == 1
    assert preview.session is session and session.position == 1600
    assert not evidence.pending.arrays["sequence"].flags.writeable
    assert not evidence.pending.contact_points["shape0"].flags.writeable
    assert len(evidence.samples) == int(preview.archive is not None)
    assert env.drain_contact_work() == []
    voice, = session.sessions.values()
    np.testing.assert_array_equal(voice.tail, tail)
    np.testing.assert_array_equal(preview.sensor.frames_mel(), patch)
    with pytest.raises(RuntimeError, match="Missing current"):
        _read(env)


def _exercise(scene, monkeypatch, fault):
    env, *_ = scene
    from sensetwin.sensors.audio.rigid_work import begin

    preview = env._preview_audio
    preview.evidence.cursor.report = begin('trace')
    _interval(*scene)
    env.drain_contact_audio()
    assert len(env.drain_contact_work()) == 1
    session = preview.session
    cursor = preview.evidence.cursor
    voice, = session.sessions.values()
    tail = voice.tail.copy()
    patch = _read(env)
    with monkeypatch.context() as inject:
        fault(inject, preview)
        with pytest.raises(RuntimeError, match="injected"):
            _interval(*scene)
    _check_pending(env, session, tail, patch, cursor)
    assert len(cursor.diagnostic()['substeps']) == cursor.steps
    _retry(env)
    report = preview.evidence.cursor.diagnostic()
    assert len(report['substeps']) == 2 * cursor.steps
    assert preview.evidence.index == 2
    assert preview.evidence.pending is None
    assert not preview.evidence.samples
    assert len(env.drain_contact_work()) == 1
    assert preview.session.position == 3200
    assert preview.pressure[0] == 2 * tail[0] > 0
    return preview.pressure.copy(), _read(env)


def _append_failure(patch, preview):
    patch.setattr(preview.archive.file, "writestr", _fail_before)


@pytest.mark.parametrize("fault", [
    lambda p, _: _fail_after(p, BenchBinding, "bind"),
    lambda p, _: _fail_after(p, _PairSession, "render_core"),
    lambda p, _: _fail_after(p, CausalMel, "push"),
    lambda p, _: _fail_after(p, _Sensor, "publish_pressure_features"),
])
def test_retry_matches_replayed_archive(tmp_path, monkeypatch, fault):
    live = _run(None, monkeypatch, fault)
    recorded = _run(tmp_path, monkeypatch, fault)
    for actual, expected in zip(live, recorded, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_retry_before_archive_write(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, _append_failure)


def _setup(monkeypatch):
    monkeypatch.setattr(_PairSession, "render_core", _cpu_drive)
    scene = _preview()
    env, *_ = scene
    env.task.task_id = "aud_04_spatula_scrape"
    env.task.verify_a04_preview = True
    env._contact_audio_observer.reset()
    return scene


def _run(folder, monkeypatch, fault):
    scene = _setup(monkeypatch)
    env, *_ = scene
    if folder is None:
        return _exercise(scene, monkeypatch, fault)
    with ExitStack() as stack:
        audio_archive.start(env, folder, stack, False)
        result = _exercise(scene, monkeypatch, fault)
        audio_archive.finish(env)
    audio, info = replay(folder / audio_archive.ARCHIVE, 2)
    assert info["pressure_max_abs_error"] == info["mel_max_abs_error"] == 0
    np.testing.assert_array_equal(audio[1600:], result[0])
    return result


def test_uncertain_append_aborts_recording(tmp_path, monkeypatch):
    scene = _setup(monkeypatch)
    env, *_ = scene
    with ExitStack() as stack:
        audio_archive.start(env, tmp_path, stack, False)
        archive = env._preview_audio.archive
        with monkeypatch.context() as inject:
            _fail_after(inject, archive.file, "writestr")
            with pytest.raises(RuntimeError, match="recapture"):
                _interval(*scene)
        with pytest.raises(RuntimeError, match="recapture"):
            _retry(env)
        assert archive.index == 0
        assert archive.file.namelist() == ["0.npz"]
        assert env.drain_contact_work() == []


@pytest.mark.parametrize("sidecar", [True, False])
def test_runtime_reuses_measured_intervals(tmp_path, monkeypatch, sidecar):
    from sensetwin.sensors.audio.automatic_contact_runtime_substeps import (
        _bind_sequence,
    )
    scene = _setup(monkeypatch)
    env, *_ = scene
    runtime = SimpleNamespace(
        cfg=SimpleNamespace(capture_substeps=sidecar), sample_index=0)
    env._automatic_contact_runtime = runtime

    def deliver(summary):
        batch = SimpleNamespace(
            time_s=summary.time_s, duration_s=env.cfg.sim.dt,
            sample_index=runtime.sample_index, dropped_samples=0,
            capture_sequence=runtime.sample_index + summary.substep_count)
        forces = summary.substep_forces
        if sidecar:
            forces = _bind_sequence(
                forces, batch, None, batch.sample_index, summary.substep_count)
        runtime.live_forces = forces
        runtime.capture = capture
        runtime.batch = batch
        env.capture_automatic_contacts()

    def capture(manager, end, duration):
        runtime.sample_index += 1
        return runtime.batch

    env._read_work = deliver
    with ExitStack() as stack:
        audio_archive.start(env, tmp_path, stack, False)
        _exercise(scene, monkeypatch, _append_failure)
        audio_archive.finish(env)
    assert runtime.sample_index == 2
    replay(tmp_path / audio_archive.ARCHIVE, 2)
