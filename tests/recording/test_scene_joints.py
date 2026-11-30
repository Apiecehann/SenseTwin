"""Passive joints survive recording and pose-only replay (docs/11-recording §9)."""

from dataclasses import replace
from types import SimpleNamespace as N
import numpy as np
import torch
import pytest
from _recording_scene import ENVS, _recorder, _step
from recording.reader import read_recording
from recording.schema import scene_joint_path, RecordingError
from tools.replay_render_scene import _snapshot, _write_poses


def test_articulated_lid_and_passive_linkage_round_trip(tmp_path):
    path = tmp_path / "joints.rrd"
    names = {"carton": ("hinge",), "robot": ("arm_0", "driver", "passive_link")}
    recorder = _recorder(path, scene_joints=names)
    values = []
    for row in range(3):
        state = {
            "carton": np.full((ENVS, 1), -0.8 + row * 0.3, dtype=np.float32),
            "robot": np.tile([row * 0.1, row * 0.2, -row * 0.2], (ENVS, 1)).astype(
                np.float32
            ),
        }
        values.append(state)
        recorder.log_row(replace(_step(row), scene_joint=state))
    recorder.close()
    recording = read_recording(path)
    assert recording.schema.version == 2
    for entity in names:
        np.testing.assert_allclose(
            recording.channel(scene_joint_path(entity)),
            np.stack([v[entity] for v in values]),
        )
    snapshot = _snapshot(recording, 2, ())
    np.testing.assert_allclose(snapshot.scene_joint["carton"], values[2]["carton"])
    writes = {}

    class Asset:
        def __init__(self, name):
            self.name = name

        def find_joints(self, wanted, preserve_order):
            assert preserve_order
            assert tuple(wanted) == names[self.name]
            return list(range(len(wanted))), wanted

        def write_joint_position_to_sim_index(self, position, joint_ids, env_ids):
            assert position.dtype == torch.float32
            writes[self.name] = position.cpu().numpy()

    env = N(
        num_envs=ENVS,
        device="cpu",
        arm_joint_ids_torch=torch.tensor([0, 1, 2]),
        finger_joint_ids=[3, 4],
        scene={n: Asset(n) for n in names},
    )
    _write_poses(env, recording, 2, ())
    for entity in names:
        np.testing.assert_allclose(writes[entity], values[2][entity])


def test_missing_hinge_row_is_refused(tmp_path):
    recorder = _recorder(tmp_path / "missing.rrd", scene_joints={"carton": ("hinge",)})
    try:
        with pytest.raises(RecordingError, match="articulation joint state"):
            recorder.log_row(_step(0))
    finally:
        recorder.close()
