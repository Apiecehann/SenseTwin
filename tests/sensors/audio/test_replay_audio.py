"""Offline PBR replay consumes bounded recorded evidence without physics."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from sensetwin.learning.recording.schema import (
    ROLE_DIAGNOSTIC, ROLE_SCENE, ChannelSpec,
)
from sensetwin.learning.visualization import replay_audio
from sensetwin.learning.visualization.observation_writer import _audio_blocks
from sensetwin.learning.visualization.replay_observation import _stream_records
from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)


class FakeRenderer:
    def __init__(self):
        self.observations = []

    def render_stream_window(self, observation):
        self.observations.append(observation)
        n = observation.n_samples
        t = np.arange(n) / replay_audio.SAMPLE_RATE
        left = 0.2 * np.sin(2 * np.pi * 220 * t)
        right = 0.1 * np.sin(2 * np.pi * 330 * t)
        return np.stack((left, right)).astype(np.float32), {"rendered": True}


def recording(rows=60, fps=30.0):
    channels = (
        ChannelSpec("diagnostics/force/jaw", "force.jaw",
                    ROLE_DIAGNOSTIC, 2),
        ChannelSpec("scene/cube/pose", "cube", ROLE_SCENE, 7),
    )
    return SimpleNamespace(
        path=Path("run/recording.rrd"), rows=rows, fps=fps,
        schema=SimpleNamespace(channels=channels, sensors={
            "audio:mic": {"shape": [64, 16, 1]}}),
        channels={"diagnostics/force/jaw": np.ones((rows, 1, 2)),
                  "scene/cube/pose": np.ones((rows, 1, 7)),
                  "sensors/audio:mic/pose": np.ones((rows, 1, 7))})


def observation(n=96000):
    pose = MicrophonePose((0.0, 0.0, 1.0))
    return CausalSceneObservation(
        mechanism_kind="solid_block_slide_impact", duration_s=2.0,
        n_samples=n, seed=7, primary_material="hardwood", contact_mu=0.35,
        events=[DiscreteStrikeEvent(0.25, 0.01, v_impact_m_s=0.4,
                                    position_m=(0.0, 0.0, 0.0))],
        microphones=(MicrophoneSpec("left", pose),
                     MicrophoneSpec("right", pose)),
        microphone_frames=(MicrophoneFrame(0.0, (pose, pose)),
                           MicrophoneFrame(2.0, (pose, pose))))


def _artifact(tmp_path, source=None):
    path = tmp_path / "audio_observation.npz"
    source = source or observation()
    replay_audio.save_observation_artifact(
        source, path, world=3, stream_records=iter(_stream_records(source)),
        audio_blocks=iter(_audio_blocks(source)))
    return path


def test_artifact_round_trip_and_streaming_stereo_wav(tmp_path):
    artifact = _artifact(tmp_path)
    with open_observation_artifact(artifact, tail_s=0) as reader:
        assert reader.world == 3
        window = next(reader.iter_windows()).observation
        assert window.events[0].position_m == (0.0, 0.0, 0.0)
        assert window.microphones[0].pose.quaternion_xyzw == (0, 0, 0, 1)
        renderer = FakeRenderer()
        out = tmp_path / "audio.wav"
        result = replay_audio.render_replay_audio(
            recording(), reader, out, renderer=renderer)
    rate, pcm = wavfile.read(out)
    assert rate == 48000 and pcm.shape == (96000, 2)
    assert pcm.dtype == np.int16 and np.isfinite(pcm).all()
    assert result["duration"] == 2.0
    assert result["peak"] == pytest.approx(0.2, abs=3e-5)
    assert result["render_metadata"]["sample_count"] == 96000
    assert len(renderer.observations) == 2


def test_observation_reader_keeps_stream_arrays_lazy(tmp_path):
    source = observation()
    source.load_n_48k = np.ones(source.n_samples)
    artifact = _artifact(tmp_path, source)
    with open_observation_artifact(artifact, core_s=0.5, pre_roll_s=0.25,
                                   tail_s=0.5) as reader:
        assert reader.scene.load_n_48k.shape == (0,)
        window = next(reader.iter_windows())
        assert window.observation.n_samples == 48000
        assert window.observation.load_n_48k.shape == (48000,)
        assert window.start_sample == 0
        assert window.stop_sample == 24000


def test_ordered_event_stream_is_forward_only_across_overlap(tmp_path):
    source = observation()
    source.events = [DiscreteStrikeEvent(at, 0.01)
                     for at in (0.25, 0.75, 1.25, 1.75)]
    artifact = _artifact(tmp_path, source)
    with open_observation_artifact(artifact, pre_roll_s=0.5,
                                   tail_s=0.5) as reader:
        seen = [event.time_s * 48000 + window.pre_roll_start_sample
                for window in reader.iter_windows()
                for event in window.observation.events
                if window.start_sample <= (
                    event.time_s * 48000 + window.pre_roll_start_sample
                ) < window.stop_sample]
    assert sorted(seen) == [12000, 36000, 60000, 84000]


def test_ordered_droplet_stream_round_trips_across_windows(tmp_path):
    source = observation()
    source.droplet_events = [(0.25, 1.0, 2.0), (1.25, 3.0, 4.0)]
    artifact = _artifact(tmp_path, source)
    with open_observation_artifact(artifact) as reader:
        assert reader.scene.droplet_events == []
        seen = [(at * 48000 + window.pre_roll_start_sample, radius,
                 amplitude)
                for window in reader.iter_windows()
                for at, radius, amplitude
                in window.observation.droplet_events
                if window.start_sample <= (
                    at * 48000 + window.pre_roll_start_sample
                ) < window.stop_sample]
    assert seen == [(12000, 1.0, 2.0), (60000, 3.0, 4.0)]


def test_missing_observation_field_is_precise(tmp_path):
    artifact = _artifact(tmp_path)
    from zipfile import ZIP_DEFLATED, ZipFile
    with ZipFile(artifact) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        arrays = archive.read("arrays.npz")
        streams = archive.read("streams.jsonl")
    del manifest["observation"]["fields"]["microphones"]
    with ZipFile(artifact, "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("arrays.npz", arrays)
        archive.writestr("streams.jsonl", streams)
    with open_observation_artifact(artifact) as reader:
        with pytest.raises(ValueError,
                           match="missing required field: microphones"):
            replay_audio.render_replay_audio(
                recording(), reader, tmp_path / "audio.wav",
                renderer=FakeRenderer())


def test_missing_required_field_fails_before_render(tmp_path):
    artifact = _artifact(tmp_path)
    from zipfile import ZIP_DEFLATED, ZipFile
    with ZipFile(artifact) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        arrays = archive.read("arrays.npz")
        streams = archive.read("streams.jsonl")
    del manifest["observation"]["fields"]["seed"]
    with ZipFile(artifact, "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("arrays.npz", arrays)
        archive.writestr("streams.jsonl", streams)
    with pytest.raises(ValueError, match="missing required field.*seed"):
        open_observation_artifact(artifact)


def test_nonfinite_render_does_not_publish(tmp_path):
    class BadRenderer(FakeRenderer):
        def render_stream_window(self, obs):
            return np.full((2, obs.n_samples), np.nan), {}
    with open_observation_artifact(_artifact(tmp_path), tail_s=0) as reader:
        with pytest.raises(ValueError, match="non-finite"):
            replay_audio.render_replay_audio(
                recording(), reader, tmp_path / "bad.wav",
                renderer=BadRenderer())
    assert not (tmp_path / "bad.wav").exists()


def test_base_without_excitation_cannot_render_silently(tmp_path):
    source = observation()
    source.events.clear()
    with open_observation_artifact(_artifact(tmp_path, source)) as reader:
        with pytest.raises(ValueError, match="no finite excitation"):
            replay_audio.render_replay_audio(
                recording(), reader, tmp_path / "silent.wav",
                renderer=FakeRenderer())
    assert not (tmp_path / "silent.wav").exists()


def test_cli_prints_metadata_without_loading_simulator(
        tmp_path, monkeypatch, capsys):
    artifact = _artifact(tmp_path)
    config = tmp_path / "task.yml"
    config.write_text("scene: {}\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(
        replay_audio, "read_recording", lambda path: recording())
    monkeypatch.setattr(
        replay_audio, "recording_path", lambda path: run / "r.rd")
    monkeypatch.setattr(replay_audio, "_renderer", lambda path: FakeRenderer())
    monkeypatch.setattr(replay_audio, "_native_path", lambda path: Path("lib"))
    out = tmp_path / "out.wav"
    monkeypatch.setattr(replay_audio, "_automatic_path", lambda *_: None)
    code = replay_audio.main([
        "--recording", str(run), "--task-config", str(config),
        "--out", str(out), "--observation", str(artifact)])
    assert code == 0
    metadata = json.loads(capsys.readouterr().out)
    assert metadata["sample_rate"] == 48000
    assert metadata["channels"] == 2
    assert metadata["force_channels"] == ["force.jaw"]
    assert metadata["body_pose_count"] == 1
    assert metadata["recorded_microphones"] == ["audio:mic"]
    assert out.is_file()


def test_render_observation_file_opens_lazy_reader(tmp_path, monkeypatch):
    artifact = _artifact(tmp_path)
    monkeypatch.setattr(
        replay_audio, "_renderer", lambda _path: FakeRenderer())
    monkeypatch.setattr(
        replay_audio, "_native_path", lambda _path: Path("lib"))
    result = replay_audio.render_observation_file(
        artifact, tmp_path / "rendered.wav", world=4)
    assert result["world"] == 4
    assert result["observation_file"] == str(artifact)


def test_recording_duration_validation_is_preserved(tmp_path):
    with open_observation_artifact(_artifact(tmp_path)) as reader:
        with pytest.raises(
                ValueError, match="does not match recording duration"):
            replay_audio.render_replay_audio(
                recording(rows=30), reader, tmp_path / "mismatch.wav",
                renderer=FakeRenderer())
    assert not (tmp_path / "mismatch.wav").exists()


def test_contact_replay_requires_sidecar(tmp_path):
    args = SimpleNamespace(automatic_contacts=None)
    with pytest.raises(FileNotFoundError, match="missing automatic contacts"):
        replay_audio._automatic_path(args, tmp_path)
