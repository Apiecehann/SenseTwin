"""Offline PBR replay consumes recorded evidence and never runs physics."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from sensetwin.learning.recording.schema import (
    ROLE_DIAGNOSTIC, ROLE_SCENE, ChannelSpec,
)
from sensetwin.learning.visualization import replay_audio
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec, ElementSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.model import (
    GroupObject, ObjectPose,
)


class FakeRenderer:
    def __init__(self):
        self.observations = []

    def render_spatial_48k(self, observation):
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
        n_samples=n, seed=7, primary_material="hardwood",
        events=[DiscreteStrikeEvent(0.25, 0.01, v_impact_m_s=0.4,
                                    position_m=(0.0, 0.0, 0.0))],
        microphones=(MicrophoneSpec("left", pose),
                     MicrophoneSpec("right", pose)),
        microphone_frames=(MicrophoneFrame(0.0, (pose, pose)),
                           MicrophoneFrame(2.0, (pose, pose))))


def test_artifact_round_trip_and_stereo_wav(tmp_path):
    source = observation()
    artifact = tmp_path / "audio_observation.npz"
    replay_audio.save_observation_artifact(source, artifact, world=3)
    restored, world = replay_audio.load_observation_artifact(artifact)
    assert world == 3
    assert restored.events[0].position_m == (0.0, 0.0, 0.0)
    assert restored.microphones[0].pose.quaternion_xyzw == (0, 0, 0, 1)
    renderer = FakeRenderer()
    out = tmp_path / "audio.wav"
    result = replay_audio.render_replay_audio(
        recording(), restored, out, renderer=renderer)
    rate, pcm = wavfile.read(out)
    assert rate == 48000 and pcm.shape == (96000, 2)
    assert pcm.dtype == np.int16 and np.isfinite(pcm).all()
    assert result["duration"] == 2.0
    assert result["events"] == 1
    assert result["peak"] == pytest.approx(0.2, abs=3e-5)
    assert result["render_metadata"] == {"rendered": True}
    assert renderer.observations == [restored]


def test_artifact_restores_nested_tuples_recursively(tmp_path):
    rotation = ((1.0, 0.0, 0.0),
                (0.0, 0.0, -1.0),
                (0.0, 1.0, 0.0))
    pose = ObjectPose(position=(0.1, 0.2, 0.3), rotation=rotation)
    element = ElementSpec("block", "solid", "hardwood", (0.1, 0.1, 0.1))
    spec = AssemblySpec(elements=(element,), junctions=())
    source = observation()
    source.group_objects = (GroupObject("block", spec, 0.1, pose=pose),)
    artifact = tmp_path / "nested_tuples.npz"
    replay_audio.save_observation_artifact(source, artifact)

    restored, _ = replay_audio.load_observation_artifact(artifact)
    assert restored.group_objects == source.group_objects
    restored_pose = restored.group_objects[0].pose
    assert restored_pose.rotation == rotation
    assert isinstance(restored_pose.rotation, tuple)
    assert all(isinstance(row, tuple) for row in restored_pose.rotation)
    with pytest.raises(TypeError):
        restored_pose.rotation[0][0] = 0.0
    with pytest.raises(FrozenInstanceError):
        restored_pose.position = (0.0, 0.0, 0.0)


def test_automatic_contacts_are_applied_before_render(tmp_path, monkeypatch):
    calls = []

    def apply(obs, artifact, *, world):
        calls.append((obs, artifact, world))
        obs.events.append(DiscreteStrikeEvent(0.1, 0.02))
        return obs, {"automatic_holds": 2}

    monkeypatch.setattr(replay_audio, "apply_automatic_contacts", apply)
    source = observation()
    source.events.clear()
    artifact = tmp_path / "base.npz"
    replay_audio.save_observation_artifact(source, artifact)
    source, _ = replay_audio.load_observation_artifact(artifact)
    result = replay_audio.render_replay_audio(
        recording(), source, tmp_path / "audio.wav",
        renderer=FakeRenderer(), automatic=object(), world=4)
    assert calls == [(source, calls[0][1], 4)]
    assert result["automatic_contacts"] == {"automatic_holds": 2}
    assert result["events"] == 1


def test_missing_observation_field_is_precise(tmp_path):
    artifact = tmp_path / "audio_observation.npz"
    replay_audio.save_observation_artifact(observation(), artifact)
    from zipfile import ZIP_DEFLATED, ZipFile

    with ZipFile(artifact) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        arrays = archive.read("arrays.npz")
    del manifest["observation"]["fields"]["microphones"]
    with ZipFile(artifact, "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("arrays.npz", arrays)
    # Construction defaults are not accepted as a substitute for recording.
    restored, _ = replay_audio.load_observation_artifact(artifact)
    with pytest.raises(ValueError, match="missing required field: microphones"):
        replay_audio.render_replay_audio(
            recording(), restored, tmp_path / "audio.wav",
            renderer=FakeRenderer())


def test_missing_required_field_and_nonfinite_render_fail(tmp_path):
    artifact = tmp_path / "audio_observation.npz"
    replay_audio.save_observation_artifact(observation(), artifact)
    from zipfile import ZIP_DEFLATED, ZipFile

    with ZipFile(artifact) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        arrays = archive.read("arrays.npz")
    del manifest["observation"]["fields"]["seed"]
    with ZipFile(artifact, "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("arrays.npz", arrays)
    with pytest.raises(ValueError, match="missing required field.*seed"):
        replay_audio.load_observation_artifact(artifact)

    class BadRenderer(FakeRenderer):
        def render_spatial_48k(self, obs):
            return np.full((2, obs.n_samples), np.nan), {}

    with pytest.raises(ValueError, match="non-finite"):
        replay_audio.render_replay_audio(
            recording(), observation(), tmp_path / "bad.wav",
            renderer=BadRenderer())
    assert not (tmp_path / "bad.wav").exists()


def test_recorded_force_is_loaded_and_checked():
    source = recording()
    assert replay_audio._recording_inputs(source)["force_channels"] == [
        "force.jaw"]
    source.channels["diagnostics/force/jaw"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="diagnostics/force/jaw.*non-finite"):
        replay_audio._recording_inputs(source)


def test_base_without_automatic_evidence_cannot_render_silently(tmp_path):
    source = observation()
    source.events.clear()
    with pytest.raises(ValueError, match="no finite excitation"):
        replay_audio.render_replay_audio(
            recording(), source, tmp_path / "silent.wav",
            renderer=FakeRenderer())
    assert not (tmp_path / "silent.wav").exists()


def test_cli_prints_metadata_without_loading_simulator(
        tmp_path, monkeypatch, capsys):
    artifact = tmp_path / "audio_observation.npz"
    replay_audio.save_observation_artifact(observation(), artifact)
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


def test_render_observation_file_uses_sidecars_without_recording(
    tmp_path, monkeypatch,
):
    artifact = tmp_path / "audio_observation.npz"
    automatic = tmp_path / "automatic_contacts.npz"
    replay_audio.save_observation_artifact(observation(), artifact, world=2)
    automatic.write_bytes(b"automatic")
    calls = []

    def load(path):
        calls.append(("load", path))
        return object()

    def apply(obs, evidence, *, world):
        calls.append(("apply", obs, evidence, world))
        return obs, {"automatic_holds": 1}

    monkeypatch.setattr(replay_audio, "load_automatic_contacts", load)
    monkeypatch.setattr(replay_audio, "apply_automatic_contacts", apply)
    monkeypatch.setattr(replay_audio, "_renderer", lambda _path: FakeRenderer())
    monkeypatch.setattr(replay_audio, "_native_path", lambda _path: Path("lib"))
    monkeypatch.setattr(
        replay_audio, "read_recording",
        lambda _path: pytest.fail("non-RRD helper read a recording"),
    )
    out = tmp_path / "rendered.wav"

    result = replay_audio.render_observation_file(
        artifact, out, automatic_path=automatic, world=4)

    rate, pcm = wavfile.read(out)
    assert rate == 48000 and pcm.shape == (96000, 2)
    assert calls[0] == ("load", automatic)
    assert calls[1][0] == "apply" and calls[1][3] == 4
    assert result["world"] == 4
    assert result["observation_file"] == str(artifact)
    assert result["automatic_contacts_file"] == str(automatic)
    assert result["automatic_contacts"] == {"automatic_holds": 1}
    assert result["render_metadata"] == {"rendered": True}


def test_recording_duration_validation_is_preserved(tmp_path):
    with pytest.raises(ValueError, match="does not match recording duration"):
        replay_audio.render_replay_audio(
            recording(rows=30), observation(), tmp_path / "mismatch.wav",
            renderer=FakeRenderer())
    assert not (tmp_path / "mismatch.wav").exists()
