"""Lazy replay artifact regressions for fixed scene and streamed frames."""
from __future__ import annotations

from dataclasses import replace
import json
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.learning.visualization import replay_audio, replay_observation
from sensetwin.learning.visualization.observation_writer import _audio_blocks
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.model import ObjectPose
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from tests.sensors.audio.test_automatic_contact_apply import (
    member, observation,
)


def _save(source, path, **kwargs):
    replay_audio.save_observation_artifact(
        source, path, stream_records=iter(
            replay_observation._stream_records(source)),
        audio_blocks=iter(_audio_blocks(source)), **kwargs)


def _framed_observation():
    source = observation((member("A"), member("B")))
    source.group_object_frames = tuple(
        GroupObjectFrame(time, tuple(replace(
            item, pose=ObjectPose((time, 0.0, 0.0)))
            for item in source.group_objects))
        for time in (0.01, 0.02))
    return source


def test_streamed_frames_and_fixed_scene_round_trip(tmp_path):
    source = _framed_observation()
    path = tmp_path / "compact.npz"
    _save(source, path, world=4)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        rows = [json.loads(line) for line in archive.read(
            "streams.jsonl").decode().splitlines()]
    assert manifest["version"] == replay_observation.VERSION
    assert "group_object_frames" not in manifest["observation"]["fields"]
    assert len([row for row in rows if row["kind"] == "frame"]) == 2
    with replay_audio.open_observation_artifact(path) as reader:
        assert reader.world == 4
        assert reader.scene.group_objects == source.group_objects
        window = next(reader.iter_windows()).observation
        assert window.group_object_frames == source.group_object_frames


def test_unhashable_spec_fields_round_trip(tmp_path):
    source = _framed_observation()

    def unhashable(member):
        elements = tuple(replace(element, dims_m=list(element.dims_m))
                         for element in member.spec.elements)
        return replace(member, spec=replace(member.spec, elements=elements))

    source.group_objects = tuple(map(unhashable, source.group_objects))
    path = tmp_path / "unhashable.npz"
    _save(source, path)
    with replay_audio.open_observation_artifact(path) as reader:
        assert replay_observation._freeze(reader.scene.group_objects) == (
            replay_observation._freeze(source.group_objects))


def test_non_shared_frame_spec_is_restored_per_record(tmp_path):
    source = _framed_observation()
    changed = replace(source.group_object_frames[0].objects[0], mass_kg=0.3)
    objects = (changed,) + source.group_object_frames[0].objects[1:]
    source.group_object_frames = (
        GroupObjectFrame(0.01, objects),) + source.group_object_frames[1:]
    path = tmp_path / "fallback.npz"
    _save(source, path)
    with replay_audio.open_observation_artifact(path) as reader:
        window = next(reader.iter_windows()).observation
        assert window.group_object_frames == source.group_object_frames
        assert np.array_equal(window.load_n_48k, source.load_n_48k)


@pytest.mark.parametrize("version", (1, 2, 3))
def test_legacy_full_materialize_format_fails_fast(tmp_path, version):
    path = tmp_path / "legacy.npz"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({
            "format": replay_observation.FORMAT, "version": version,
            "observation": {"mechanism_kind": "x", "duration_s": 1.0,
                            "n_samples": 48000, "seed": 1}}))
    with pytest.raises(ValueError, match="unsupported.*format"):
        replay_audio.open_observation_artifact(path)


def test_moving_microphone_frames_stream_across_windows(tmp_path):
    source = observation((member("A"),))
    source.duration_s = 2.0
    source.n_samples = 96000
    source.microphones = (MicrophoneSpec(
        "moving", MicrophonePose((0.0, 0.0, 1.0))),)
    source.microphone_frames = tuple(
        MicrophoneFrame(at, (MicrophonePose((at, 0.0, 1.0)),))
        for at in (0.0, 0.5, 1.0, 1.5, 2.0))
    path = tmp_path / "moving.npz"
    _save(source, path)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert "microphone_frames" not in manifest["observation"]["fields"]
    with replay_audio.open_observation_artifact(
            path, core_s=1.0, pre_roll_s=0, tail_s=0) as reader:
        windows = list(reader.iter_windows())
    assert [w.observation.microphone_frames[0].time_s for w in windows] == [
        0.0, 0.0]
    assert [w.observation.microphone_frames[-1].time_s for w in windows] == [
        1.0, 1.0]
    assert windows[1].observation.microphone_frames[0].poses[0].position == (
        1.0, 0.0, 1.0)


def test_v3_fixed_microphone_frames_fail_fast(tmp_path):
    source = _framed_observation()
    source.duration_s = 2.0
    source.n_samples = 96000
    source.microphones = (MicrophoneSpec(
        "fixed", MicrophonePose((0.0, 0.0, 1.0))),)
    source.microphone_frames = (
        MicrophoneFrame(0.0, (MicrophonePose((0.0, 0.0, 1.0)),)),
        MicrophoneFrame(2.0, (MicrophonePose((0.0, 0.0, 1.0)),)),
    )
    path = tmp_path / "fixed-mics.npz"
    _save(source, path)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        arrays = archive.read("arrays.npz")
        rows = [json.loads(line) for line in archive.read(
            "streams.jsonl").decode().splitlines()]
    microphones = [row["value"] for row in rows
                   if row["kind"] == "microphone"]
    manifest["observation"]["fields"]["microphone_frames"] = microphones
    rows = [row for row in rows if row["kind"] != "microphone"]
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("arrays.npz", arrays)
        archive.writestr("streams.jsonl", "\n".join(
            json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="microphone_frames.*stream"):
        replay_audio.open_observation_artifact(path)


def test_stream_records_and_audio_blocks_keep_fixed_order(tmp_path):
    source = _framed_observation()
    source.duration_s = 2.0
    source.n_samples = 96000
    source.load_n_48k = np.full(96000, 1.0, dtype=np.float64)
    source.events = [DiscreteStrikeEvent(0.2, 0.01)]
    source.droplet_events = [(0.1, 0.0, 0.0)]
    source.microphone_frames = (MicrophoneFrame(
        0.4, (MicrophonePose((0.0, 0.0, 1.0)),)),)
    path = tmp_path / "ordered.npz"
    _save(source, path)
    with ZipFile(path) as archive:
        rows = [json.loads(line) for line in archive.read(
            "streams.jsonl").decode().splitlines()]
        members = [name for name in archive.namelist()
                   if name.startswith("streams/array_")]
    assert [row["kind"] for row in rows] == [
        "droplet", "event", "frame", "frame", "microphone"]
    assert members == ["streams/array_0.npy"]


def test_failed_stream_does_not_publish_partial_observation(tmp_path):
    source = _framed_observation()
    path = tmp_path / "atomic.npz"
    path.write_bytes(b"previous")

    def broken_records():
        yield "frame", source.group_object_frames[0]
        raise RuntimeError("stream failed")

    with pytest.raises(RuntimeError, match="stream failed"):
        replay_audio.save_observation_artifact(
            source, path, stream_records=broken_records(),
            audio_blocks=iter(_audio_blocks(source)))
    assert path.read_bytes() == b"previous"
    assert not list(tmp_path.glob("*.tmp"))


def test_missing_audio_blocks_do_not_publish_partial_observation(tmp_path):
    source = _framed_observation()
    source.load_n_48k = np.ones(source.n_samples)
    path = tmp_path / "incomplete.npz"
    with pytest.raises(ValueError, match="audio blocks are incomplete"):
        replay_audio.save_observation_artifact(
            source, path, audio_blocks=iter(()), stream_records=iter(
                replay_observation._stream_records(source)))
    assert not path.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_writer_never_serializes_stream_history(tmp_path):
    source = _framed_observation()
    source.events = _UnreadableHistory()
    source.droplet_events = _UnreadableHistory()
    source.group_object_frames = _UnreadableHistory()
    source.microphone_frames = _UnreadableHistory()
    replay_audio.save_observation_artifact(
        source, tmp_path / "fixed-only.npz", stream_records=iter(()),
        audio_blocks=iter(_audio_blocks(source)))


def test_full_convenience_api_requires_explicit_streams(tmp_path):
    source = _framed_observation()
    with pytest.raises(TypeError):
        replay_audio.save_observation_artifact(source, tmp_path / "x.npz")


class _UnreadableHistory:
    def __iter__(self):
        raise AssertionError("writer traversed stream history")
