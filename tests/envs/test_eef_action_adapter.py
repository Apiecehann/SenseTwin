"""Numerical contracts for the base-frame EEF action adapter."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.mdp import robotiq
from sensetwin.envs.eef_actions import (
    _EefChannels,
    _delta_eef_target,
    _eef_state,
    _gripper_opening_to_channel,
    _gripper_width,
    _rotvec_to_matrix,
    _validate_delta_actions,
)
from sensetwin.math.rotation import quat_to_matrix


def test_eef_state_has_quaternion_and_rot6d_encodings() -> None:
    position = torch.tensor([[1.0, 2.0, 3.0]])
    orientation = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    root_position = torch.tensor([[0.5, 1.0, 1.5]])
    root_orientation = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    gripper = torch.tensor([[0.02]])

    quaternion = _eef_state(
        position,
        orientation,
        root_position,
        root_orientation,
        gripper,
        8,
    )
    rot6d = _eef_state(
        position,
        orientation,
        root_position,
        root_orientation,
        gripper,
        10,
    )

    torch.testing.assert_close(
        quaternion[0, :3],
        torch.tensor([0.5, 1.0, 1.5]),
    )
    torch.testing.assert_close(
        quaternion[0, 3:7],
        torch.tensor([0.0, 0.0, 0.0, 1.0]),
    )
    torch.testing.assert_close(
        rot6d[0, 3:9],
        torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
    )
    assert quaternion.shape == (1, 8)
    assert rot6d.shape == (1, 10)
    assert quaternion[0, -1].item() == pytest.approx(0.02)


def test_eef_state_removes_the_robot_base_rotation() -> None:
    half = math.sqrt(0.5)
    position = torch.tensor([[1.0, 0.0, 0.0]])
    orientation = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    root_position = torch.zeros((1, 3))
    root_orientation = torch.tensor([[0.0, 0.0, half, half]])
    gripper = torch.zeros((1, 1))

    state = _eef_state(
        position,
        orientation,
        root_position,
        root_orientation,
        gripper,
        8,
    )

    torch.testing.assert_close(
        state[0, :3],
        torch.tensor([0.0, -1.0, 0.0]),
        atol=1.0e-6,
        rtol=0.0,
    )


def test_eef_state_encodings_share_the_same_pose() -> None:
    half = math.sqrt(0.5)
    position = torch.tensor([[0.4, -0.2, 0.7]])
    orientation = torch.tensor([[0.0, half, 0.0, half]])
    root_position = torch.tensor([[0.1, 0.2, 0.3]])
    root_orientation = torch.tensor([[0.0, 0.0, half, half]])
    gripper = torch.tensor([[0.025]])

    quaternion = _eef_state(
        position,
        orientation,
        root_position,
        root_orientation,
        gripper,
        8,
    )
    rot6d = _eef_state(
        position,
        orientation,
        root_position,
        root_orientation,
        gripper,
        10,
    )
    rotation = quat_to_matrix(quaternion[:, 3:7])
    encoded_columns = torch.cat(
        [rotation[:, :, 0], rotation[:, :, 1]],
        dim=-1,
    )

    torch.testing.assert_close(quaternion[:, :3], rot6d[:, :3])
    torch.testing.assert_close(rot6d[:, 3:9], encoded_columns)
    torch.testing.assert_close(quaternion[:, 7], rot6d[:, 9])


def test_rotvec_exp_is_the_expected_quarter_turn() -> None:
    rotation = _rotvec_to_matrix(
        torch.tensor([[0.0, 0.0, math.pi / 2]])
    )
    expected = torch.tensor(
        [
            [
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ]
    )
    torch.testing.assert_close(rotation, expected, atol=1.0e-6, rtol=0.0)


def test_delta_eef_target_applies_translation_and_rotation() -> None:
    base = _rotvec_to_matrix(
        torch.tensor([[0.0, 0.0, math.pi / 2]])
    )
    action = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2, 0.02]]
    )
    position, rotation = _delta_eef_target(
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.eye(3).reshape(1, 3, 3),
        base,
        action,
    )
    torch.testing.assert_close(
        position,
        torch.tensor([[1.0, 1.0, 0.0]]),
        atol=1.0e-6,
        rtol=0.0,
    )
    torch.testing.assert_close(
        rotation,
        _rotvec_to_matrix(action[:, 3:6]),
        atol=1.0e-6,
        rtol=0.0,
    )


def test_gripper_opening_maps_to_symmetric_channel() -> None:
    command = _gripper_opening_to_channel(
        torch.tensor([[0.01, 0.03, 0.05, 0.09]]),
        closed=0.01,
        opened=0.05,
    )
    torch.testing.assert_close(
        command,
        torch.tensor([[-1.0, 0.0, 1.0, 1.0]]),
    )


def test_environment_gripper_uses_task_endpoints() -> None:
    env = SimpleNamespace(
        cfg=SimpleNamespace(gripper_closed_q=0.01, gripper_open_q=0.05)
    )
    command = _EefChannels.gripper_channel_actions(
        env,
        torch.tensor([[0.03]]),
    )
    torch.testing.assert_close(command, torch.zeros((1, 1)))


def test_gripper_state_reads_physical_width(monkeypatch) -> None:
    monkeypatch.setattr(
        robotiq,
        "gripper_position_warp",
        lambda _env: torch.tensor([[0.03, 0.05, 0.7]]),
    )
    monkeypatch.setattr(
        "sensetwin.envs.eef_actions.wp.to_torch",
        lambda value: value,
    )
    env = SimpleNamespace(finger_joint_ids=(0, 1))
    torch.testing.assert_close(
        _gripper_width(env),
        torch.tensor([[0.04]]),
    )


@pytest.mark.parametrize(
    "action",
    [
        torch.zeros((1, 6)),
        torch.full((1, 7), torch.nan),
    ],
)
def test_delta_eef_validation_rejects_invalid_rows(action) -> None:
    with pytest.raises(ValueError, match="must be|NaN or Inf"):
        _validate_delta_actions(action)


def test_eef_state_rejects_unknown_state_width() -> None:
    with pytest.raises(ValueError, match="state_dim"):
        _eef_state(
            torch.zeros((1, 3)),
            torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
            torch.zeros((1, 3)),
            torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
            torch.zeros((1, 1)),
            9,
        )
