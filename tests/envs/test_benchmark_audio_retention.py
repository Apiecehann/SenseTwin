"""Check that live audio only retains evidence required by consumers."""

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import (
    aud05_strings, audio_archive, audio_replay, run_one, strict_audio,
)
from tests.envs.test_a05_strings import calibration, context, set_pose, tuning
from tests.envs.test_benchmark_audio_archive import _record
from tests.envs.test_benchmark_audio_preview import _read
from tests.envs.test_benchmark_strict_audio import environment


def attempt(dataset=False, **kwargs):
    task = strict_audio.configure(tuning(), calibration, **kwargs)
    ctx = context()
    env = environment(ctx)
    strict_audio.start(env, ctx, task, dataset=dataset)
    for step in range(1, 9):
        set_pose(ctx, .004, .02 * step)
        ctx.on_contact_substep(ctx, step / 240)
        env.sim.step += 1
    strict_audio.publish(env, ctx)
    return task, ctx, _read(env)[..., 0]


def test_live_only(monkeypatch):
    monkeypatch.setattr(aud05_strings, "StringRecorder", None)
    monkeypatch.setattr(strict_audio, "Recording", None)
    monkeypatch.setattr(aud05_strings.Drive, "finish", None)
    _, ctx, patch = attempt(persist=False)
    receiver = ctx.strict_receiver
    assert np.isfinite(patch).all()
    assert receiver.drive.angles is None
    assert not any((receiver.adc, receiver.observed, receiver.pressure))
    assert strict_audio.finish(ctx, 1).frames == 1
    receiver.received += 1
    with pytest.raises(ValueError, match="incomplete receiver"):
        strict_audio.finish(ctx, 1)


def test_no_outputs(tmp_path):
    task, ctx, _ = attempt(outputs=())
    result = strict_audio.finish(ctx, 1)
    path = tmp_path / "empty.npz"
    strict_audio.save(result, path, task)
    assert not path.exists()


def test_dataset_only(monkeypatch):
    monkeypatch.setattr(aud05_strings.Drive, "finish", None)
    _, ctx, patch = attempt(persist=False, dataset=True)
    result = strict_audio.finish(ctx, 1)
    np.testing.assert_array_equal(result.patches, patch)


def test_verify_only(tmp_path):
    task, ctx, patch = attempt(persist=False, outputs=(), verify=True)
    metrics = {}
    recording = strict_audio.finish_attempt(ctx, 1, True, metrics)
    assert metrics["strict_audio_verified"]
    np.testing.assert_array_equal(recording.patches, patch)
    path = tmp_path / "strict.npz"
    strict_audio.save(recording, path, task)
    assert not path.exists()


def test_partial_archive(tmp_path):
    task, ctx, _ = attempt(outputs=("config",))
    recording = strict_audio.finish(ctx, 1)
    assert recording.patches is recording.adc is recording.pressure is None
    path = tmp_path / "config.npz"
    strict_audio.save(recording, path, task)
    with np.load(path) as data:
        assert data["frames"] == 1
        assert "microphone_json" in data


def test_a04_online(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_archive, "_encode", None)
    monkeypatch.setattr(audio_replay, "replay", None)
    wave = _record(tmp_path, monkeypatch, verify=False)
    assert not (tmp_path / audio_archive.ARCHIVE).exists()
    written = []
    monkeypatch.setattr(audio_replay, "_write", lambda *a: written.append(a))
    state = NS(writer=NS(frames=3))
    audio_archive.export(wave, tmp_path, state)
    np.testing.assert_array_equal(written[0][1]["audio"], np.concatenate(wave))
    state.writer.frames = 2
    with pytest.raises(ValueError, match="frame count"):
        audio_archive.export(wave, tmp_path, state)


def test_a04_switch(monkeypatch):
    args = ["run_one", "aud_04_spatula_scrape", "--verify-a04-preview"]
    monkeypatch.setattr(sys, "argv", args)
    assert run_one.resolve(run_one.options()).verify_a04_preview
    args.pop()
    assert not getattr(run_one.resolve(run_one.options()),
                       "verify_a04_preview", False)


def test_no_fill_compression(monkeypatch):
    from sensetwin.envs.sim2real_bench import aud03_adapter
    from tests.envs import test_a03_evidence as fill

    monkeypatch.setattr(aud03_adapter, "GzipFile", None)
    result = fill.run((1, 2, 0), fill.calibration(), persist=False)
    assert result.frames == 1


def test_live_liquid_completion(monkeypatch):
    from sensetwin.envs.sim2real_bench import aud01_adapter
    from tests.envs import test_a01_adapter as liquid

    monkeypatch.setattr(aud01_adapter, "pack", None)
    calibration = liquid.LiquidCalibration(liquid.model(), liquid.measured)
    stream = aud01_adapter.Subscription(calibration, None, retain=False)
    assert stream.windows is None
    with pytest.raises(ValueError, match="incomplete liquid"):
        stream.complete(1)
