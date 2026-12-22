"""Verify the tuning reset uses the sampled noise on selected rows."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch

from sensetwin.envs.sim2real_bench.benchmark_lifecycle import _LifecycleMixin
from sensetwin.envs.sim2real_bench.aud05_tuning import tuning


def _robot():
    robot = Mock()
    robot.data.default_joint_pos.torch = torch.zeros(3, 8)
    robot.data.default_joint_vel.torch = torch.zeros(3, 8)
    robot.data.joint_pos_limits.torch = torch.tensor([-3., 3.]).expand(3, 8, 2)
    robot.data.joint_pos_target.torch = torch.ones(3, 8)
    return robot


def _env():
    env = _LifecycleMixin()
    env.task = tuning()
    env.variant_id = 0
    arm = NS(arm_ids=list(range(6)), finger_ids=[6, 7])
    env.servo = NS(left=arm, right=arm)
    env.scene = dict(robot_left=_robot(), robot_right=_robot())
    env._episodes = [NS(spec=env._sample(i)) for i in range(3)]
    return env


def test_tuning_reset():
    env = _env()
    ids = torch.tensor([2, 0])
    env._reset_robots(ids)
    for name, joint, gap in (
        ("robot_left", -.606557, .016),
        ("robot_right", .206832, .030),
    ):
        robot = env.scene[name]
        target = robot.set_joint_position_target.call_args.args[0]
        assert target[1].eq(1.).all()
        assert target[ids, 6:].eq(gap).all()
        for i in ids:
            noise = env._episodes[i].spec.robot_joint_noise[name]
            assert abs(target[i, 0] - joint - float(noise[0])) < 1e-6
        assert robot.data.default_joint_pos.torch.eq(0.).all()


def test_other_arms_keep_model_defaults():
    env = _env()
    env.task = NS(task_id="other", robot_mode="aloha_bimanual")
    env._reset_robots(torch.tensor([1]))
    for robot in env.scene.values():
        target = robot.set_joint_position_target.call_args.args[0]
        assert target[1, 6:].eq(0.).all()
