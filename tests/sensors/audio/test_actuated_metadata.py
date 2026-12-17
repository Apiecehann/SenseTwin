"""Actuated identity survives acceptance capture and legacy restoration."""
from __future__ import annotations

import json
from zipfile import ZipFile

from sensetwin.envs.audio_motion.acceptance_audio import (
    AcceptanceAudioObserver,
)
from sensetwin.learning.visualization.observation_writer import _audio_blocks
from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from sensetwin.learning.visualization.replay_observation import (
    _stream_records, save_observation_artifact,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import flat_plate_scene
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObject, GroupObjectFrame,
)
from tests.sensors.audio.test_run_task_audio import _env


def _observation():
    scene = flat_plate_scene()
    objects = (
        GroupObject("specimen", scene, 0.1, actuated=False),
        GroupObject("finger", scene, 0.1, actuated=True),
    )
    return CausalSceneObservation(
        mechanism_kind="group_impact", duration_s=1.0 / 48000,
        n_samples=1, seed=7, group_objects=objects,
        group_object_frames=(GroupObjectFrame(0.0, objects),),
    )


def _save(source, path):
    save_observation_artifact(
        source, path, stream_records=iter(_stream_records(source)),
        audio_blocks=iter(_audio_blocks(source)))


def _read_manifest(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read("manifest.json"))


def _remove_actuated(items):
    for item in items:
        item["fields"].pop("actuated", None)


def _strip_stream_objects(members):
    rows = [json.loads(line) for line in members["streams.jsonl"].splitlines()]
    for row in rows:
        _remove_actuated(row["value"]["fields"]["objects"])
    members["streams.jsonl"] = "\n".join(
        json.dumps(row) for row in rows).encode("utf-8")


def _write_members(path, members):
    with ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def _without_actuated_fields(path):
    with ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(members["manifest.json"])
    fields = manifest["observation"]["fields"]
    _remove_actuated(fields["group_objects"])
    members["manifest.json"] = json.dumps(manifest).encode("utf-8")
    _strip_stream_objects(members)
    _write_members(path, members)


def _actuated(items):
    return {item.id: item.actuated for item in items}


def test_acceptance_objects_mark_only_robot_members_actuated(monkeypatch):
    from tests.sensors.audio.test_run_task_audio import _robot_geometry

    monkeypatch.setattr(
        "sensetwin.envs.audio_motion.acceptance_audio."
        "robot_collider_geometry", lambda env, bodies: _robot_geometry())
    observer = AcceptanceAudioObserver(_env())
    objects = observer.objects()
    assert _actuated(objects) == {
        "table": False, "specimen": False, "support": False,
        "left_finger": True, "right_finger": True, "hand": True,
    }
    assert all(item.is_static == (item.id == "table") for item in objects)


def test_observation_artifact_round_trip_preserves_actuated(tmp_path):
    source = _observation()
    path = tmp_path / "actuated.npz"
    _save(source, path)
    manifest = _read_manifest(path)
    encoded = manifest["observation"]["fields"]["group_objects"]
    assert [item["fields"]["actuated"] for item in encoded] == [False, True]
    with ZipFile(path) as archive:
        frame = json.loads(archive.read("streams.jsonl").splitlines()[0])
    streamed = frame["value"]["fields"]["objects"]
    assert [item["fields"]["actuated"] for item in streamed] == [False, True]
    with open_observation_artifact(path, tail_s=0) as reader:
        assert _actuated(reader.scene.group_objects) == {
            "specimen": False, "finger": True,
        }
        window = next(reader.iter_windows()).observation
        assert _actuated(window.group_object_frames[0].objects) == {
            "specimen": False, "finger": True,
        }


def test_old_observation_artifact_defaults_actuated_to_false(tmp_path):
    path = tmp_path / "old.npz"
    _save(_observation(), path)
    _without_actuated_fields(path)
    with open_observation_artifact(path, tail_s=0) as reader:
        assert _actuated(reader.scene.group_objects) == {
            "specimen": False, "finger": False,
        }
        window = next(reader.iter_windows()).observation
        assert _actuated(window.group_object_frames[0].objects) == {
            "specimen": False, "finger": False,
        }
