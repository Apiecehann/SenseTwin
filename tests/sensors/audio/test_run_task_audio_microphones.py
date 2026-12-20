"""Scene-owned microphone registration for Sonic Collide audio capture."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.audio_motion.acceptance_audio import (
    AcceptanceAudioObserver, microphones,
)
from sensetwin.sensors.kinds import SensorCfg
from test_run_task_audio import _Array, _env


@pytest.fixture(autouse=True)
def _mock_robot_collider_geometry(monkeypatch):
    from test_run_task_audio import _robot_geometry

    monkeypatch.setattr(
        "sensetwin.envs.audio_motion.acceptance_audio."
        "robot_collider_geometry", lambda env, bodies: _robot_geometry())


class _PoseEntity:
    def __init__(self, pose):
        self.pose = np.asarray(pose, dtype=np.float64)
        self.reads = []

    def pose_w(self):
        self.reads.append(self.pose.copy())
        return _Array([self.pose])


class _AudioScene(dict):
    def __init__(self, entities):
        super().__init__(entities)
        self.reads = []

    def __getitem__(self, name):
        self.reads.append(name)
        return super().__getitem__(name)


def test_collide_declares_ordered_world_frame_pbr_microphones():
    from sensetwin.envs.audio_motion.collide import CollideCfg

    entries = CollideCfg().sensors.entries
    audio = tuple(entry for entry in entries if entry.kind == "audio")
    assert [entry.name for entry in audio] == ["left", "right"]
    assert [entry.pos for entry in audio] == [
        (0.22, -0.38, 0.28), (0.78, 0.38, 0.28)]
    assert all(entry.bind == "world" for entry in audio)
    assert all(entry.rot == (0.0, 0.0, 0.0, 1.0) for entry in audio)
    assert all(entry.renderer == "pbr" for entry in audio)
    assert all(entry.role == "observe" for entry in audio)
    assert any(entry.name == "scene" and entry.kind == "camera"
               for entry in entries)
    assert {entry.name for entry in entries if entry.kind == "contact"} == {
        "contact", "hand_contact"}


def test_audio_entries_define_specs_and_runtime_poses_keep_order(
        monkeypatch):
    from sensetwin.envs.audio_motion import acceptance_audio

    env = _env()
    env.cfg.sensors.entries = (
        SimpleNamespace(kind="camera", name="scene"),
        SensorCfg(name="rear", kind="audio", role="observe", renderer="pbr",
                  microphone_model="empirical_reference",
                  bind="world", pos=(1., 2., 3.), rot=(0., 0., 0., 1.)),
        SensorCfg(name="front", kind="audio", role="observe", renderer="pbr",
                  microphone_model="empirical_reference",
                  bind="world", pos=(4., 5., 6.),
                  rot=(0., 0., np.sqrt(0.5), np.sqrt(0.5))),
    )
    rear = _PoseEntity((0.1, -0.2, 0.3, 0., 0., 0., 1.))
    front = _PoseEntity((0.4, 0.5, 0.6, 0., np.sqrt(0.5), 0., np.sqrt(0.5)))
    env.scene = _AudioScene({"audio_rear": rear, "audio_front": front})

    def no_legacy_registry():
        raise AssertionError("scene entries must own the microphone registry")

    monkeypatch.setattr(acceptance_audio, "microphones", no_legacy_registry)
    observer = AcceptanceAudioObserver(env)
    assert [spec.id for spec in observer.mics] == ["rear", "front"]
    assert [spec.parent_id for spec in observer.mics] == ["world", "world"]
    assert observer.mics[0].pose.position == (1., 2., 3.)
    assert observer.mics[1].pose.quaternion_xyzw == pytest.approx(
        (0., 0., np.sqrt(0.5), np.sqrt(0.5)))

    frame = observer.microphone_frame(0.25)
    assert frame.time_s == 0.25
    assert [pose.position for pose in frame.poses] == [
        (0.1, -0.2, 0.3), (0.4, 0.5, 0.6)]
    assert frame.poses[1].quaternion_xyzw == pytest.approx(front.pose[3:])
    assert env.scene.reads == ["audio_rear", "audio_front"]
    assert [len(entity.reads) for entity in (rear, front)] == [1, 1]

    front.pose[:3] = (0.7, 0.8, 0.9)
    moved = observer.microphone_frame(0.5)
    assert moved.poses[1].position == (0.7, 0.8, 0.9)
    assert env.scene.reads == ["audio_rear", "audio_front"] * 2
    assert [len(entity.reads) for entity in (rear, front)] == [2, 2]


@pytest.mark.parametrize("field", ["microphone_seed", "model"])
def test_missing_microphone_evidence_fails(field):
    import json
    from sensetwin.learning.visualization.observation_reader import (
        _validate_manifest_record,
    )
    from sensetwin.learning.visualization.observation_writer import (
        _scene_manifest,
    )

    observer = AcceptanceAudioObserver(_env())
    scene = observer.observation(0.1, 42, (), (), ())
    manifest = json.loads(_scene_manifest(scene, 0)[0])
    fixed = manifest["observation"]["fields"]
    spec = fixed["microphones"][0]["fields"]
    target = spec if field == "model" else fixed
    del target[field]
    with pytest.raises(ValueError, match="microphone"):
        _validate_manifest_record(manifest)


def test_trial_and_acquisition_seeds_are_independent():
    env = _env()
    env._automatic_contact_runtime = SimpleNamespace(
        live_audio=SimpleNamespace(seed=37))
    observer = AcceptanceAudioObserver(env)
    scene = observer.observation(0.1, 42, (), (), ())
    assert scene.seed == 42
    assert scene.microphone_seed == 37


def test_microphone_fallback_keeps_legacy_pair_without_audio_entries():
    observer = AcceptanceAudioObserver(_env())
    assert observer.mics == microphones()
    frame = observer.microphone_frame(0.0)
    assert [spec.id for spec in observer.mics] == ["left", "right"]
    assert tuple(frame.poses) == tuple(spec.pose for spec in microphones())
