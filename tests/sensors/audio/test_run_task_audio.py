"""Synthetic run_task audio artifact and acceptance-sheet tests."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.content.audio_geometry.collide import BLOCKS
from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.envs.audio_motion.acceptance_audio import (
    AcceptanceAudioObserver, group_specs, microphones,
)
from sensetwin.envs.audio_motion.collider_geometry import ColliderGeometry
from sensetwin.learning.visualization.replay_audio import (
    open_observation_artifact,
)
from sensetwin.sensors.audio.automatic_contact_mapping import _matches
from sensetwin.sensors.audio.automatic_contact_ports import authored_ports
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    compile_group_plan,
)
from sensetwin.runtime.runner.run_task_audio import (
    RunTaskAudioCapture, open_run_task_audio,
)


def _robot_geometry():
    return {
        "left_finger": ColliderGeometry(
            (0.0175, 0.0152, 0.0165), (0, 0, 0), 0.015, True, "test_usd"),
        "right_finger": ColliderGeometry(
            (0.0175, 0.0152, 0.0165), (0, 0, 0), 0.015, True, "test_usd"),
        "hand": ColliderGeometry(
            (0.08, 0.08, 0.12), (0, 0, 0), 0.73, True, "test_usd"),
    }


@pytest.fixture(autouse=True)
def _mock_robot_collider_geometry(monkeypatch):
    def geometry(env, bodies):
        assert bodies == {
            "left_finger": "panda_leftfinger",
            "right_finger": "panda_rightfinger", "hand": "panda_hand",
        }
        return _robot_geometry()

    monkeypatch.setattr(
        "sensetwin.envs.audio_motion.acceptance_audio."
        "robot_collider_geometry", geometry)

class _Array:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def __getitem__(self, index):
        return _Array(self.values[index])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _Entity:
    def __init__(self, position):
        self.data = SimpleNamespace(root_link_pose_w=SimpleNamespace(
            torch=_Array([(*position, 0.0, 0.0, 0.0, 1.0)])))


def _env():
    contacts = AutomaticContactCfg(capture_radius_m=2.0)
    cfg = SimpleNamespace(
        scene=SimpleNamespace(
            num_envs=1,
            table=SimpleNamespace(spawn=SimpleNamespace(
                size=(1.2, 0.8, 0.05)))),
        sim=SimpleNamespace(dt=1.0 / 600.0), decimation=20,
        sensors=SimpleNamespace(automatic_contacts=contacts),
    )
    runtime = SimpleNamespace(cfg=contacts, source_paths=[])
    runtime.set_source_observation_path = lambda path: (
        runtime.source_paths.append(path))
    recorder = SimpleNamespace(
        ready=True,
        shape_labels=("/World/envs/env_0/Table",
                      "/World/envs/env_0/AudioSpecimen/Mesh",
                      "/World/envs/env_0/AudioSupport/Mesh",
                      "/World/envs/env_0/Robot/panda_leftfinger/"
                      "left_finger_pad",
                      "/World/envs/env_0/Robot/panda_rightfinger/"
                      "right_finger_pad",
                      "/World/envs/env_0/Robot/panda_hand/hand_capsule"),
        body_labels=("/World/envs/env_0/Table",
                     "/World/envs/env_0/AudioSpecimen",
                     "/World/envs/env_0/AudioSupport",
                     "/World/envs/env_0/Robot/panda_link1",
                     "/World/envs/env_0/Robot/panda_link2",
                     "/World/envs/env_0/Robot/panda_hand"),
        shape_body=(0, 1, 2, 3, 4, 5),
        _shape_body_cpu=(0, 1, 2, 3, 4, 5),
    )
    env = SimpleNamespace(
        cfg=cfg, _automatic_contact_runtime=runtime,
        _automatic_contact_recorder=recorder, saved=[],
        scene={
            "table": _Entity((0.5, 0.0, -0.025)),
            "specimen": _Entity((0.5, -0.14, 0.02)),
            "support": _Entity((0.5, 0.015, 0.02)),
            "robot": SimpleNamespace(data=SimpleNamespace(
                body_names=("panda_link1", "panda_link2", "panda_hand"),
                body_link_pose_w=SimpleNamespace(torch=_Array([[
                    (0.4, -0.1, 0.3, 0.0, 0.0, 0.0, 1.0),
                    (0.4, 0.1, 0.3, 0.0, 0.0, 0.0, 1.0),
                    (0.4, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0),
                ]])))),
        },
    )

    def save(path):
        assert (Path(path).parent / "audio_observation.npz").is_file()
        env.saved.append(Path(path))
        Path(path).write_bytes(b"automatic")

    env.save_automatic_contacts = save
    return env


def _manifest(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read("manifest.json"))


def _assert_block_graph(element, name):
    assert element.dims_m == BLOCKS[name]["size"]
    assert element.material == ("steel" if name == "specimen" else "hardwood")
    normals = {port.normal for port in element.ports}
    assert {(0.0, 0.0, -1.0), (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0)} <= normals


def _assert_robot_graphs(specs):
    for name in ("left_finger", "right_finger", "hand"):
        element = specs[name].elements[0]
        assert element.material == "steel"
        assert len(element.ports) == 6


def test_acceptance_graphs_use_scene_geometry_and_physical_faces():
    specs = group_specs(_env().cfg, _robot_geometry())
    assert set(specs) == {"table", "specimen", "support", "left_finger",
                          "right_finger", "hand"}
    assert specs["table"].elements[0].dims_m == (1.2, 0.8, 0.05)
    for name in ("specimen", "support"):
        _assert_block_graph(specs[name].elements[0], name)
    _assert_robot_graphs(specs)
    for spec in specs.values():
        element = spec.elements[0]
        assert element.rigid_body and element.vector_traction
        assert set(spec.contact_ports) == set(spec.support_ports)
    table_ports = specs["table"].elements[0].ports
    assert all(port.position[2] == pytest.approx(0.025)
               for port in table_ports)
    assert all(port.normal == (0.0, 0.0, 1.0) for port in table_ports)
    assert len(microphones()) == 2


def test_approximated_robot_geometry_is_marked_unsupported_for_realness():
    observer = AcceptanceAudioObserver(_env())
    hand = observer.robot_geometry["hand"]
    observer.robot_geometry["hand"] = replace(hand, exact=False)
    assert observer._geometry_basis().endswith(":approximated")
    assert "excluded from physical-realness acceptance" in (
        observer._geometry_note())


def test_acceptance_group_specs_compile_with_bounded_mode_counts():
    observer = AcceptanceAudioObserver(_env())
    plan = compile_group_plan(observer.objects())
    assert len(plan.groups) == 6
    sizes = []
    for compiled in plan.groups:
        frequencies = compiled.compiled.bank.frequency_hz
        assert frequencies.size < 1000
        assert np.isfinite(frequencies).all()
        sizes.append(frequencies.size)
    assert sum(sizes) > 0


def test_table_capture_grid_accepts_unique_match_and_reports_ties():
    observer = AcceptanceAudioObserver(_env())
    policy = replace(
        observer.contacts.runtime_policy(), capture_radius_m=0.026)
    ports = tuple(port for port in authored_ports(observer.objects(), policy)
                  if port.member_id == "table")
    centre = next(port for port in ports if port.position == (0.0, 0.0, 0.0))
    assert _matches(ports, (), centre.position, centre.normal,
                    policy) == ((centre, None),)
    assert len(_matches(ports, (), (0.025, 0.0, 0.0), centre.normal,
                        policy)) == 2


def test_label_probe_binds_exact_shapes_and_bodies():
    env = _env()
    bound = AcceptanceAudioObserver(env).contacts
    assert bound.shape_members == {
        "/World/envs/env_0/Table": "table",
        "/World/envs/env_0/AudioSpecimen/Mesh": "specimen",
        "/World/envs/env_0/AudioSupport/Mesh": "support",
        "/World/envs/env_0/Robot/panda_leftfinger/left_finger_pad":
            "left_finger",
        "/World/envs/env_0/Robot/panda_rightfinger/right_finger_pad":
            "right_finger",
        "/World/envs/env_0/Robot/panda_hand/hand_capsule": "hand",
    }
    assert bound.body_members[
        "/World/envs/env_0/Robot/panda_link1"] == "left_finger"
    assert bound.body_members[
        "/World/envs/env_0/Robot/panda_link2"] == "right_finger"
    assert set(bound.body_members.values()) == {
        "table", "specimen", "support", "left_finger", "right_finger", "hand"}
    assert env._automatic_contact_runtime.cfg is bound


def test_label_probe_preserves_graph_drift_policy():
    env = _env(); contacts = env.cfg.sensors.automatic_contacts
    contacts.graph_rotation_drift_deg = 30.0
    contacts.graph_normal_drift_deg = 45.0
    contacts.graph_position_drift_m = 0.004
    bound = AcceptanceAudioObserver(env).contacts
    assert bound.graph_rotation_drift_deg == pytest.approx(30.0)
    assert bound.graph_normal_drift_deg == pytest.approx(45.0)
    assert bound.graph_position_drift_m == pytest.approx(0.004)


def test_ready_model_proxy_pose_preserves_finger_contact_mapping():
    observer = AcceptanceAudioObserver(_env())
    objects = {item.id: item for item in observer.objects()}
    assert objects["left_finger"].pose.position == pytest.approx(
        (0.4, -0.1, 0.3))
    policy = observer.contacts.runtime_policy()
    ports = authored_ports(tuple(objects.values()), policy)
    finger = next(port for port in ports if port.member_id == "left_finger"
                  and port.normal == (0.0, 0.0, 1.0))
    specimen = next(port for port in ports if port.member_id == "specimen"
                    and port.normal == (0.0, 0.0, -1.0))
    matches = _matches((finger,), (specimen,), (0.5, -0.14, 0.0),
                       (0.0, 0.0, 1.0), policy)
    assert len(matches) == 1
    assert matches[0][0].member_id == "left_finger"
    assert matches[0][1].member_id == "specimen"


def test_label_probe_refuses_missing_body_with_available_labels():
    env = _env()
    env._automatic_contact_recorder.body_labels = ("Table", "AudioSpecimen")
    with pytest.raises(ValueError, match="one body for support.*available"):
        AcceptanceAudioObserver(env)


def test_capture_saves_base_observation_before_automatic_artifact(tmp_path):
    env = _env()
    capture = RunTaskAudioCapture(
        env, tmp_path, AcceptanceAudioObserver(env))
    reads = []
    original = capture.iter_frames

    def counted_frames():
        reads.append(1)
        yield from original()

    capture.iter_frames = counted_frames
    capture.start_episode(7)
    pose = env.scene["specimen"].data.root_link_pose_w.torch.values
    pose[0, 0] += 0.01
    capture.capture_step()
    capture.capture_step()
    capture.finish_episode(2)

    payload = _manifest(tmp_path / "audio_observation.npz")
    observation = payload["observation"]["fields"]
    assert payload["world"] == 0
    assert observation["duration_s"] == pytest.approx(2.0 / 30.0)
    assert observation["n_samples"] == 3200
    assert observation["seed"] == 7
    assert observation["group_auto_measured"] is False
    streams = [json.loads(line) for line in ZipFile(
        tmp_path / "audio_observation.npz").read(
            "streams.jsonl").decode().splitlines()]
    assert not any(row["kind"] == "event" for row in streams)
    assert observation["friction_sources"] == []
    assert len(observation["group_objects"]) == 6
    frames = [row["value"] for row in streams if row["kind"] == "frame"]
    assert [frame["fields"]["time_s"] for frame in frames] == pytest.approx(
        [0.0, 1.0 / 30.0, 2.0 / 30.0])
    assert "microphone_frames" not in observation
    mic_frames = [row["value"] for row in streams
                  if row["kind"] == "microphone"]
    assert len(mic_frames) == 3
    assert all(len(frame["fields"]["poses"]) == 2 for frame in mic_frames)
    assert env.saved == [tmp_path / "automatic_contacts.npz"]
    assert env._automatic_contact_runtime.source_paths == [
        tmp_path / "audio_observation.npz"]
    with open_observation_artifact(
            tmp_path / "audio_observation.npz") as reader:
        assert reader.world == 0 and reader.scene.events == []
        assert reader.scene.group_auto_measured is False
    assert len(reads) == 3


def test_capture_refuses_step_count_mismatch(tmp_path):
    env = _env()
    capture = RunTaskAudioCapture(
        env, tmp_path, AcceptanceAudioObserver(env))
    capture.start_episode(7)
    capture.capture_step()
    with pytest.raises(ValueError, match="episode counted 2"):
        capture.finish_episode(2)
    assert not (tmp_path / "audio_observation.npz").exists()


def test_generic_hook_is_opt_in():
    env = _env()
    env.cfg.sensors.automatic_contacts = None
    assert open_run_task_audio(env, "unused") is None
