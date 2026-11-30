"""Slow granular discharge must not trigger a timed reversal (control §8)."""

from types import SimpleNamespace
import math

import pytest
import torch

from control.audio_contents import AudioContentsController


@pytest.mark.parametrize('mode', ['granular_pour', 'pour', 'fill'])
def test_late_granular_discharge_keeps_the_mouth_down(mode):
    pose = torch.tensor([[.5, 0., .16, 0., 0., 0., 1.]])
    env = SimpleNamespace(
        cfg=SimpleNamespace(interaction=mode, gripper_closed_q=.028),
        device='cpu',
    )
    class Scene(dict):
        env_origins = torch.zeros((1, 3))
    env.scene = Scene(specimen=SimpleNamespace(data=SimpleNamespace(
        root_link_pose_w=SimpleNamespace(torch=pose))))
    controller = AudioContentsController()
    controller.servo = SimpleNamespace(
        position=lambda env: pose[:, :3] + torch.tensor([[0., 0., .04]]),
        rotation=lambda env: torch.eye(3)[None],
        act=lambda env, position, rotation, width: rotation,
    )
    controller.phase = 'interact'
    controller.tick = 800
    rotation = controller.act(env)
    mouth_up = rotation[0, 2, 2]
    if mode == 'granular_pour':
        assert mouth_up < 0  # Gravity can still carry grains out of the cup.
    else:
        assert mouth_up > .99  # Existing liquid return phases remain upright.
    torch.testing.assert_close(rotation @ rotation.transpose(1, 2), torch.eye(3)[None])


@pytest.mark.parametrize('mode', ['pour', 'fill'])
def test_side_transfer_pours_away_from_palm_toward_receiver(mode):
    pose = torch.tensor([[.5, .14, .34, 0., 0., 0., 1.]])
    class Scene(dict):
        env_origins = torch.zeros((1, 3))
    env = SimpleNamespace(cfg=SimpleNamespace(interaction=mode, gripper_closed_q=.028,
                                             pour_angle_sign=1.0), device='cpu')
    env.scene = Scene(specimen=SimpleNamespace(data=SimpleNamespace(
        root_link_pose_w=SimpleNamespace(torch=pose))))
    controller = AudioContentsController()
    grip_offset = torch.tensor([0., .042/math.sqrt(2), .015+.042/math.sqrt(2)])
    controller.servo = SimpleNamespace(
        position=lambda env: pose[:, :3] + grip_offset,
        rotation=lambda env: torch.eye(3)[None],
        act=lambda env, position, rotation, width: (position, rotation),
    )
    controller.phase, controller.tick = 'interact', 220
    hand, rotation = controller.act(env)
    centre = hand - (rotation @ grip_offset)
    mouth = centre + rotation[:, :, 2] * .04
    assert mouth[0, 1] < centre[0, 1]
    assert abs(float(mouth[0, 1]) - .1) < .003
    assert hand[0, 2] - mouth[0, 2] > .02  # The hand clears the falling stream.
