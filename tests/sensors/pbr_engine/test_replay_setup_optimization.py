"""Compatibility regressions for compact Sonic-Collide replay artifacts."""
from __future__ import annotations

from dataclasses import fields, replace
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from sensetwin.learning.visualization import replay_audio, replay_observation
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.model import ObjectPose
from tests.sensors.audio.test_automatic_contact_apply import (
    member, observation,
)


def _framed_observation():
    source = observation((member("A"), member("B")))
    source.group_object_frames = tuple(
        GroupObjectFrame(time, tuple(replace(
            item, pose=ObjectPose((time, 0.0, 0.0)))
            for item in source.group_objects))
        for time in (0.01, 0.02))
    return source


def _assert_observation_equal(actual, expected):
    for field in fields(expected):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(right, np.ndarray):
            assert np.array_equal(left, right)
        else:
            assert left == right


def _write_legacy(source, path):
    arrays = {}
    record = replay_observation._json_default(source, arrays)
    payload = {"format": replay_observation.FORMAT, "version": 1, "world": 4,
               "observation": record}
    text = json.dumps(payload, default=lambda value: (
        replay_observation._json_default(value, arrays)))
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", text)
        archive.writestr("arrays.npz", buffer.getvalue())


def test_compact_round_trip_preserves_frames_and_arrays(tmp_path):
    source = _framed_observation()
    path = tmp_path / "compact.npz"
    replay_audio.save_observation_artifact(source, path, world=4)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["version"] == replay_observation.VERSION
    encoded = manifest["observation"]["fields"]["group_object_frames"]
    assert len(encoded["__compact_frames__"]) == 2
    restored, world = replay_audio.load_observation_artifact(path)
    assert world == 4
    _assert_observation_equal(restored, source)
    assert restored.group_object_frames[0].objects[0] is not (
        restored.group_object_frames[1].objects[0])


def test_legacy_v1_artifact_remains_readable(tmp_path):
    source = _framed_observation()
    path = tmp_path / "legacy.npz"
    _write_legacy(source, path)
    restored, world = replay_audio.load_observation_artifact(path)
    assert world == 4
    _assert_observation_equal(restored, source)


def test_unhashable_spec_fields_round_trip(tmp_path):
    source = _framed_observation()

    def unhashable(member):
        elements = tuple(replace(element, dims_m=list(element.dims_m))
                         for element in member.spec.elements)
        return replace(member, spec=replace(member.spec, elements=elements))

    source.group_objects = tuple(map(unhashable, source.group_objects))
    source.group_object_frames = tuple(
        GroupObjectFrame(frame.time_s, tuple(map(unhashable, frame.objects)))
        for frame in source.group_object_frames)
    path = tmp_path / "unhashable.npz"
    replay_audio.save_observation_artifact(source, path)
    restored, _ = replay_audio.load_observation_artifact(path)
    assert replay_observation._freeze(restored.group_objects) == (
        replay_observation._freeze(source.group_objects))
    assert replay_observation._freeze(restored.group_object_frames) == (
        replay_observation._freeze(source.group_object_frames))


def test_non_shared_frame_spec_falls_back_to_full_records(tmp_path):
    source = _framed_observation()
    changed = replace(source.group_object_frames[0].objects[0],
                      mass_kg=0.3)
    objects = (changed,) + source.group_object_frames[0].objects[1:]
    source.group_object_frames = (
        GroupObjectFrame(0.01, objects),) + source.group_object_frames[1:]
    path = tmp_path / "fallback.npz"
    replay_audio.save_observation_artifact(source, path)
    restored, _ = replay_audio.load_observation_artifact(path)
    _assert_observation_equal(restored, source)
