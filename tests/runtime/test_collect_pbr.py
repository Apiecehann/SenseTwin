"""Fake-based coverage for same-run PBR collection boundaries."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from scripts import collect_artifacts, collect_audio, collect_loop
from scripts.collect_loop import CollectionRun, start_collection
from scripts.collect_wave import CollectWave


class FakeAudioCapture:
    def __init__(self, events=None):
        self.events = events if events is not None else []
        self.finished = []

    def start_episode(self, seed):
        self.events.append(("start", seed))

    def capture_step(self):
        self.events.append("capture")

    def finish_episode(self, steps):
        self.events.append(("finish", steps))
        self.finished.append(steps)


def _session(audio, *, only_success=False, num_envs=1):
    return collect_loop.CollectionSession(
        args=SimpleNamespace(max_steps=30, only_success=only_success),
        env=SimpleNamespace(),
        cfg=SimpleNamespace(),
        specs={},
        ep_recorder=SimpleNamespace(
            after_step=lambda *_args: audio.events.append("after_step"),
            discard=lambda _env: audio.events.append("discard"),
        ),
        controller=SimpleNamespace(last_phase="place"),
        trial_plan=SimpleNamespace(
            seed_of=lambda trial: 100 + trial,
            report=lambda *_args: None,
        ),
        num_envs=num_envs,
        target_eps=1,
        started_at=0.0,
        audio_capture=audio,
    )


def _setup(audio, tmp_path: Path):
    return SimpleNamespace(
        args=SimpleNamespace(no_audio=False, task="SenseTwin-Sonic-Collide-v0"),
        paths=SimpleNamespace(audio=tmp_path / "audio"),
        cfg=SimpleNamespace(sensors=SimpleNamespace(
            automatic_contacts=object(), audio_observe=("left", "right"))),
        specs={},
        env=SimpleNamespace(
            drain_episodes=lambda: [], save_automatic_contacts=lambda _p: None),
        ep_recorder=SimpleNamespace(discard=lambda _env: None),
        controller=SimpleNamespace(reset=lambda: None),
        trial_plan=SimpleNamespace(seed_of=lambda trial: 100 + trial),
        num_envs=1,
        target_eps=1,
        fps=30.0,
        started_at=0.0,
        audio_capture=audio,
    )


def test_reset_starts_capture_only_for_first_wave(monkeypatch, tmp_path):
    events = []
    audio = FakeAudioCapture(events)
    setup = _setup(audio, tmp_path)
    session = start_collection(setup)
    assert session.audio_capture is audio
    run = CollectionRun(setup, session)
    monkeypatch.setattr(
        collect_loop, "reset_trials",
        lambda *_args, **_kwargs: events.append("reset"),
    )

    run._reset_wave(((0, 7),))
    run.wave_index = 1
    run._reset_wave(((0, 8),))

    assert events == ["reset", ("start", 107), "reset"]


def test_commit_captures_after_step_before_exporter(tmp_path):
    audio = FakeAudioCapture()
    session = _session(audio)
    wave = CollectWave(session, ((0, 0),), 0)

    wave.commit(None, SimpleNamespace(forces_n=(1.0,)), None, 29)

    assert audio.events == ["capture", "after_step"]
    later = CollectWave(session, ((0, 1),), 1)
    later.commit(None, SimpleNamespace(forces_n=(1.0,)), None, 29)
    assert audio.events == ["capture", "after_step", "after_step"]


@pytest.mark.parametrize(
    ("only_success", "success", "wave_index", "env_id", "kept"),
    (
        (False, True, 0, 0, True),
        (True, False, 0, 0, False),
        (False, True, 1, 0, True),
        (False, True, 0, 1, True),
    ),
)
def test_finish_audio_only_for_kept_first_episode(
    tmp_path, only_success, success, wave_index, env_id, kept,
):
    audio = FakeAudioCapture()
    num_envs = env_id + 1
    session = _session(
        audio, only_success=only_success, num_envs=num_envs)
    wave = object.__new__(CollectWave)
    wave.session = session
    wave.wave_index = wave_index
    wave.active = [env == env_id for env in range(num_envs)]
    wave.trial_by_env = {env_id: 3}

    def store(env, *_args):
        session.collected_episodes.append(SimpleNamespace(length=2))
        wave._finish_audio(env, 2)

    wave._store_episode = store
    wave._discard_episode = lambda *_args: audio.events.append("discard")
    wave.finish_episode(
        {"env_id": env_id, "success": success, "steps": 2}, 1)

    expected = kept and wave_index == 0 and env_id == 0
    assert audio.finished == ([2] if expected else [])


def test_capture_owns_automatic_contact_save(tmp_path):
    audio = FakeAudioCapture()
    setup = _setup(audio, tmp_path)
    saved = []
    setup.env.save_automatic_contacts = saved.append
    run = CollectionRun(setup, _session(audio))

    run._save_driver()

    assert saved == []


def _export_setup(tmp_path: Path, renderer="pbr"):
    audio = tmp_path / "audio"
    audio.mkdir()
    return SimpleNamespace(
        args=SimpleNamespace(audio_renderer=renderer, dub_audio=False),
        paths=SimpleNamespace(audio=audio, root=tmp_path),
    )


def test_pbr_export_uses_sidecars_and_muxes_without_worldsonus(
    tmp_path, monkeypatch,
):
    setup = _export_setup(tmp_path)
    calls = []

    def render(observation, out, *, automatic_path, world):
        calls.append((observation, automatic_path, world))
        out.write_bytes(b"wav")
        return {"sample_rate": 48000, "channels": 2}

    def run(command, *, check):
        calls.append((command, check))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        "sensetwin.learning.visualization.replay_audio."
        "render_observation_file", render)
    monkeypatch.setattr(collect_audio.subprocess, "run", run)
    monkeypatch.setattr(collect_audio, "_ffmpeg_executable", lambda: "ffmpeg")
    monkeypatch.setattr(
        collect_audio, "_dub_audio",
        lambda *_args: pytest.fail("PBR called WorldSonus"),
    )

    result = collect_audio.export_audio(
        setup, SimpleNamespace(), tmp_path / "video_silent.mp4")

    observation = tmp_path / "audio" / "audio_observation.npz"
    automatic = tmp_path / "audio" / "automatic_contacts.npz"
    assert calls[0] == (observation, automatic, 0)
    command = calls[1][0]
    assert calls[1][1] is True
    assert command[command.index("-c:v") + 1] == "copy"
    assert command[command.index("-c:a") + 1] == "aac"
    assert command[command.index("-ar") + 1] == "48000"
    assert result["strategy"] == "pbr"
    assert result["rendered_wav"] == str(tmp_path / "audio" / "rendered.wav")
    assert result["video_pbr"] == str(tmp_path / "video_pbr.mp4")
    assert not (tmp_path / "audio" / "contact_driver.npz").exists()


def test_pbr_render_failure_propagates_before_mux(tmp_path, monkeypatch):
    setup = _export_setup(tmp_path)

    def fail(*_args, **_kwargs):
        raise RuntimeError("native render failed")

    monkeypatch.setattr(
        "sensetwin.learning.visualization.replay_audio."
        "render_observation_file", fail)
    monkeypatch.setattr(
        collect_audio.subprocess, "run",
        lambda *_args, **_kwargs: pytest.fail("mux ran after render failure"),
    )

    with pytest.raises(RuntimeError, match="native render failed"):
        collect_audio.export_audio(
            setup, SimpleNamespace(), tmp_path / "video_silent.mp4")


def test_pbr_export_preserves_additive_render_report(tmp_path, monkeypatch):
    setup = _export_setup(tmp_path)
    report = {"sample_rate": 48000, "wav": {"peak_dbfs": None},
              "energy_audit": {"modal_input_work_j": 0.0}}

    def render(observation, out, **_kwargs):
        out.write_bytes(b"wav")
        return report

    monkeypatch.setattr(
        "sensetwin.learning.visualization.replay_audio."
        "render_observation_file", render)
    monkeypatch.setattr(collect_audio.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(collect_audio, "_ffmpeg_executable", lambda: "ffmpeg")
    result = collect_audio.export_audio(
        setup, SimpleNamespace(), tmp_path / "video_silent.mp4")
    assert result["render"] is report
    assert result["render"]["energy_audit"]["modal_input_work_j"] == 0.0


def test_summary_json_contains_additive_audio_render(tmp_path):
    setup = SimpleNamespace(
        args=SimpleNamespace(task="SenseTwin-Sonic-Collide-v0", scenery="",
                             robot="robot", renderer="newton_warp",
                             depth_profile="clean"),
        paths=SimpleNamespace(root=tmp_path), spec_hash="hash", target_eps=1,
        controller=SimpleNamespace(diagnostic_summary=lambda: {}),
        trial_plan=SimpleNamespace(summary=lambda: {}), fps=30.0,
        started_at=0.0)
    session = SimpleNamespace(
        collected_episodes=[SimpleNamespace(success=True, length=2)],
        attempted_episodes=1, episode_outcomes=[], ep0_scene_frames=[1],
        ep0_success=True, ep_sensed_records=[{}])
    audio = {"strategy": "pbr", "render": {
        "wav": {"peak_dbfs": None}, "energy_audit": {
            "modal_input_work_j": 0.0}}}
    summary = collect_artifacts.write_summary(
        setup, session, (tmp_path / "data.h5", ""), {}, {}, audio,
        tmp_path / "silent.mp4")
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["audio"]["render"] == audio["render"]
    assert saved["controller_diagnostics"] == {}
    assert summary["audio"]["render"]["wav"]["peak_dbfs"] is None


def test_pbr_mux_failure_propagates(tmp_path, monkeypatch):
    setup = _export_setup(tmp_path)
    monkeypatch.setattr(
        "sensetwin.learning.visualization.replay_audio."
        "render_observation_file",
        lambda observation, out, **_kwargs: out.write_bytes(b"wav") or {},
    )
    monkeypatch.setattr(collect_audio, "_ffmpeg_executable", lambda: "ffmpeg")

    def fail(*_args, **_kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(collect_audio.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        collect_audio.export_audio(
            setup, SimpleNamespace(), tmp_path / "video_silent.mp4")


def test_worldsonus_missing_driver_keeps_existing_noop(tmp_path, monkeypatch):
    setup = _export_setup(tmp_path, renderer="worldsonus")
    monkeypatch.setattr(
        collect_audio, "_pbr_audio_artifacts",
        lambda *_args: pytest.fail("WorldSonus dispatched to PBR"),
    )

    assert collect_audio.export_audio(
        setup, SimpleNamespace(), tmp_path / "video_silent.mp4") == {}
