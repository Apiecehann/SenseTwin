"""Batch order and snapshot ownership at the Bench policy boundary."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench import benchmark_surfaces as surfaces
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.benchmark_state import EpisodeState
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


@pytest.fixture(params=[1, 4])
def env(request):
    bench = object.__new__(BenchmarkEnv)
    bench.num_envs = request.param
    bench.device = torch.device("cpu")
    return bench


def _robot(n, offset):
    pos = torch.arange(n * 16, dtype=torch.float32).view(n, 16) + offset
    robot = NS(
        data=NS(
            joint_pos=NS(torch=pos),
            joint_vel=NS(torch=pos + 200),
            body_link_pose_w=NS(torch=pos[:, :14].view(n, 2, 7)),
        )
    )
    robot.set_joint_position_target = lambda t: setattr(robot, "target", t)
    return robot


def _servo(arm):
    return NS(
        arm_ids=arm,
        hand_id=1,
        tool=NS(position=lambda poses: poses[:, 0, :3]),
    )


def _expected(robot, arm, grip):
    pos = robot.data.joint_pos.torch
    return torch.cat(
        (
            pos[:, arm],
            pos[:, [grip]],
            pos[:, arm] + 200,
            pos[:, :3],
            pos[:, 10:14],
        ),
        dim=1,
    )


def test_franka_order_signs_and_snapshot(env):
    arm = [1, 5, 3, 4, 2, 7, 6]
    env.task = NS(robot_mode="franka_robotiq")
    servo = env.servo = _servo(arm)
    servo.driver_ids = [9, 8]
    servo.spring_ids = [10, 13]
    servo.coupler_ids = [11, 12]
    servo.follower_ids = [14, 15]
    robot = _robot(env.num_envs, 100)
    env.scene = {"robot": robot}
    expected = _expected(robot, arm, 9)
    state = env.read_state()
    action = torch.arange(env.num_envs * 8).float().view(-1, 8)
    env._apply_targets(action)
    pos = robot.data.joint_pos.torch
    assert torch.equal(robot.target[:, 0], pos[:, 0])
    assert torch.equal(robot.target[:, arm], action[:, :7])
    angle = action[:, 7:8].expand(-1, 4)
    assert torch.equal(robot.target[:, [9, 8, 10, 13]], angle)
    assert torch.equal(robot.target[:, [11, 12, 14, 15]], -angle)
    pos.zero_()
    assert torch.equal(state, expected)


def test_aloha_order_and_both_fingers(env):
    arm = [4, 2, 1, 5, 0, 3]
    env.task = NS(robot_mode="aloha_bimanual")
    env.servo = NS(left=_servo(arm), right=_servo(arm))
    env.servo.left.finger_ids = [8, 7]
    env.servo.right.finger_ids = [6, 9]
    left, right = _robot(env.num_envs, 30), _robot(env.num_envs, 90)
    env.scene = {"robot_left": left, "robot_right": right}
    expected = torch.cat(
        (_expected(left, arm, 8), _expected(right, arm, 6)), dim=1
    )
    assert torch.equal(env.read_state(), expected)
    action = torch.arange(env.num_envs * 14).float().view(-1, 14)
    env._apply_targets(action)
    assert torch.equal(left.target[:, arm + [8, 7]], action[:, [*range(7), 6]])
    assert torch.equal(
        right.target[:, arm + [6, 9]], action[:, [*range(7, 14), 13]]
    )


@pytest.mark.parametrize("views", [("scene",), ("wrist", "scene")])
def test_strided_rgb_snapshot(env, views, monkeypatch):
    env.cfg = NS(sensors=NS(observe=views))
    rgba = torch.arange(env.num_envs * 24).byte().view(-1, 2, 3, 4)
    env.scene = {"scene": rgba[..., :3], "wrist": rgba[..., 1:]}
    monkeypatch.setattr(surfaces, "camera_entity_name", str)
    monkeypatch.setattr(surfaces, "frame_buffer", lambda t: NS(torch=t))
    monkeypatch.setattr(surfaces, "pre_render_ovrtx_cameras", lambda *_: None)
    expected = torch.stack([env.scene[v].float() / 255 for v in views], 1)
    actual = env.read_cameras()
    rgba.zero_()
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected.flatten(1))


def test_tactile_rows_and_empty_forces(env):
    env.scene = {}
    seen = []

    def read(*args, env_index, pad_forces, force_n):
        seen.append((env_index, pad_forces, force_n))
        return {"left": _pad(env_index), "right": _pad(env_index + 10)}

    env.visual_tactile = NS(read=read)
    env.sim = NS(physics_manager=NS(get_model=int, get_state_0=int))
    indices = torch.arange(env.num_envs).float()
    env._last_pad_forces = {"right": indices + 1, "left": -indices}
    rgb = env.sensed_group("tactile")
    for i in range(env.num_envs):
        assert seen[i] == (i, {"right": i + 1, "left": -i}, i + 1)
        assert rgb[i, :, 0, 0, 0].tolist() == [i, i + 10]
    seen.clear()
    env._last_pad_forces = {}
    depth = env.sensed_group("tactile_depth")
    for i in range(env.num_envs):
        assert seen[i] == (i, None, 0.0)
        assert depth[i, :, 0, 0, 0].tolist() == [i, i + 10]


def _pad(value):
    return NS(
        frame=NS(rgb=np.full((2, 3, 3), value, dtype=np.uint8)),
        diagnostics=NS(depth_m=np.full((2, 3), value, dtype=np.float32)),
    )


def test_nonzero_returns_stop_on_first_success(env):
    env._episodes = [
        EpisodeState(EpisodeSpec(seed=i), object())
        for i in range(env.num_envs)
    ]
    env.check_episode = lambda i: (i == 0, {})
    env._finish_successes(torch.arange(env.num_envs) - 1.5)
    env.check_episode = lambda i: (True, {})
    env._finish_successes(torch.full((env.num_envs,), 5.0))
    events = env.drain_episodes()
    assert events[0]["total_return"] == -1.5
    for i in range(1, env.num_envs):
        assert events[i]["total_return"] == i + 3.5
    assert env.drain_episodes() == []
