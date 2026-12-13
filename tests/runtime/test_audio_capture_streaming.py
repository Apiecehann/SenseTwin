"""Run-task audio capture retains no episode frames in streaming mode."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from sensetwin.runtime.runner.run_task_audio import RunTaskAudioCapture
from sensetwin.runtime.telemetry import ChunkSpool, Record


@dataclass(frozen=True)
class Frame:
    time_s: float
    objects: tuple


class Observer:
    def objects(self):
        return ("object",)

    def microphone_frame(self, time_s):
        return {"time_s": time_s, "poses": ("mic",)}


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
    spool = ChunkSpool(tmp_path / "frames", chunk_size=16)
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
    assert (tmp_path / "frames" / "manifest.jsonl").is_file()
    assert saved == [tmp_path / "automatic_contacts.npz"]


def test_non_streaming_finish_releases_both_frame_lists(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sensetwin.runtime.runner.run_task_audio.GroupObjectFrame",
        Frame,
    )
    saved = []
    env = SimpleNamespace(
        cfg=SimpleNamespace(sim=SimpleNamespace(dt=0.02), decimation=2),
        save_automatic_contacts=saved.append,
    )

    class OfflineObserver(Observer):
        def observation(self, duration, seed, objects, frames, mic_frames):
            assert len(frames) == len(mic_frames) == 2
            return SimpleNamespace(duration_s=duration)

    monkeypatch.setattr(
        "sensetwin.learning.visualization.replay_audio."
        "save_observation_artifact",
        lambda observation, path: path.write_bytes(b"observation"),
    )
    capture = RunTaskAudioCapture(env, tmp_path, OfflineObserver())
    capture.start_episode(7)
    capture.capture_step()
    capture.finish_episode(1)
    assert capture._frames == [] and capture._mic_frames == []
