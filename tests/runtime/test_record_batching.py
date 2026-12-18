"""Recorder host transfers preserve values while batching columns."""

import numpy as np
import torch

import sensetwin.runtime.record as record_module
from sensetwin.runtime.record import EpisodeRecorder


def test_joint_and_action_gathers_each_use_one_host_transfer(
    monkeypatch,
) -> None:
    recorder = EpisodeRecorder.__new__(EpisodeRecorder)
    recorder.arm_ids = (0, 2)
    recorder.finger_ids = (1, 3)
    recorder._command_columns = (1, 3)
    joints = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    target = joints + 100.0
    actions = joints + 200.0
    transfers = []
    original = record_module._host_values

    def host(values):
        transfers.append(tuple(values.shape))
        return original(values)

    monkeypatch.setattr(record_module, "_host_values", host)
    state = recorder._joint_state(joints)
    action = recorder._action_values(target, actions)
    index = recorder._indices(recorder.arm_ids, joints.device)
    recorder._joint_state(joints)

    assert recorder._indices(recorder.arm_ids, joints.device) is index
    assert transfers == [(2, 4), (2, 4), (2, 4)]
    np.testing.assert_array_equal(
        state[0], joints[:, [0, 2]].numpy()
    )
    np.testing.assert_array_equal(
        state[1], joints[:, [1, 3]].numpy()
    )
    np.testing.assert_array_equal(
        action[0], target[:, [0, 2]].numpy()
    )
    np.testing.assert_array_equal(
        action[1], actions[:, [1, 3]].numpy()
    )


def test_joint_state_keeps_arm_then_finger_order() -> None:
    recorder = EpisodeRecorder.__new__(EpisodeRecorder)
    recorder.arm_ids = (4, 1)
    recorder.finger_ids = (7, 0)
    joints = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    state_joint, state_gripper = recorder._joint_state(joints)
    np.testing.assert_array_equal(
        state_joint, joints[:, [4, 1]].numpy()
    )
    np.testing.assert_array_equal(
        state_gripper, joints[:, [7, 0]].numpy()
    )
