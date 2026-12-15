"""Run-task audio capture retains no episode frames in streaming mode."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from sensetwin.runtime.runner.run_task_audio import RunTaskAudioCapture
from sensetwin.runtime.telemetry.framed import BinaryChunkSpool
from sensetwin.runtime.telemetry.records import Record
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose,
)


@dataclass(frozen=True)
class Frame:
    time_s: float
    objects: tuple


class Observer:
    def objects(self):
        return ("object",)

    def microphone_frame(self, time_s):
        pose = MicrophonePose((0.0, 0.0, 1.0))
        return MicrophoneFrame(time_s, (pose,))


def test_frames_append_and_streaming_finish_releases_history(tmp_path,
                                                              monkeypatch):
    monkeypatch.setattr(
        "sensetwin.runtime.runner.run_task_audio.GroupObjectFrame",
        Frame,
    )
    saved = []
    env = SimpleNamespace(
        cfg=SimpleNamespace(sim=SimpleNamespace(dt=0.02), decimation=2),
        save_automatic_contacts=saved.append,
    )
    spool = BinaryChunkSpool(tmp_path / "audio_frames.spool", chunk_size=16)
    capture = RunTaskAudioCapture(
        env, tmp_path, Observer(), spool_factory=lambda: spool,
        record_factory=lambda name, fields, *, seq: Record(
            "event", name, seq=seq, fields=tuple(fields.items())),
    )
    capture.start_episode(7)
    for _ in range(100):
        capture.capture_step()
    assert capture.frames == () and capture.mic_frames == ()
    assert spool.record_count == 101
    capture.finish_episode(100)
    assert (tmp_path / "audio_frames.spool" / "manifest.jsonl").is_file()
    assert saved == [tmp_path / "automatic_contacts.npz"]


def test_default_capture_uses_framed_binary_spool(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sensetwin.runtime.runner.run_task_audio.GroupObjectFrame", Frame)
    saved = []
    env = SimpleNamespace(
        cfg=SimpleNamespace(sim=SimpleNamespace(dt=0.02), decimation=2),
        save_automatic_contacts=saved.append,
    )
    capture = RunTaskAudioCapture(env, tmp_path, Observer())
    capture.start_episode(7)
    capture.capture_step()
    assert capture.frames == () and capture.mic_frames == ()
    capture.finish_episode(1)
    assert (tmp_path / "audio_frames.spool" / "manifest.jsonl").is_file()
    assert len(tuple(capture.iter_frames())) == 2


def test_failed_observation_write_does_not_publish_contacts(tmp_path,
                                                            monkeypatch):
    monkeypatch.setattr(
        "sensetwin.runtime.runner.run_task_audio.GroupObjectFrame",
        Frame,
    )
    saved = []
    env = SimpleNamespace(
        cfg=SimpleNamespace(sim=SimpleNamespace(dt=0.02), decimation=2),
        save_automatic_contacts=saved.append,
    )
    capture = RunTaskAudioCapture(env, tmp_path, Observer())
    capture.start_episode(7)

    def fail(*args, **kwargs):
        raise RuntimeError("observation failed")

    monkeypatch.setattr(
        "sensetwin.runtime.runner.run_task_audio.save_observation_artifact",
        fail,
    )
    with pytest.raises(RuntimeError, match="observation failed"):
        capture.finish_episode(0)
    assert saved == []
    assert not (tmp_path / "audio_observation.npz").exists()
