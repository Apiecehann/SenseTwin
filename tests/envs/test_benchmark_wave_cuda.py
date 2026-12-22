"""Optional native Newton check of full and partial Bench resets."""

import os

import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.runtime.trial_reset import reset_evaluation_wave, reset_trials
from sensetwin.sensors.vision.camera_sample_state import _CACHE


def snapshot(env):
    robot = env.scene["robot"].data
    values = dict(
        policy=env.read_state(),
        rgb=env.read_cameras(),
        positions=robot.joint_pos.torch,
        velocities=robot.joint_vel.torch,
        targets=robot.joint_pos_target.torch,
    )
    for name in env.scene.benchmark_entity_names:
        data = env.scene[name].data
        values[name] = data.root_link_pose_w.torch
        values[name + "_velocity"] = data.root_com_vel_w.torch
    return {key: value.cpu().clone() for key, value in values.items()}


def compare(env, pairs):
    sensor = env.scene["camera_scene"]
    frames = np.full(4, 7)
    setattr(sensor, _CACHE, {"frames": frames})
    reset_trials(env, pairs, seed_of=lambda trial: 1000 + trial)
    reference = snapshot(env)
    expected_frames = frames.copy()
    cpu = torch.get_rng_state()
    gpu = torch.cuda.get_rng_state()

    reset_trials(env, pairs, seed_of=lambda trial: 2000 + trial)
    frames[:] = 7
    rows = {i: (trial, 1000 + trial) for i, trial in pairs}
    reset_evaluation_wave(env, rows)
    actual = snapshot(env)
    assert torch.equal(cpu, torch.get_rng_state())
    assert torch.equal(gpu, torch.cuda.get_rng_state())
    assert np.array_equal(expected_frames, frames)
    for key in reference:
        assert torch.equal(actual[key], reference[key]), key
    return actual


@pytest.mark.skipif(
    os.getenv("SENSETWIN_WAVE_CUDA") != "1",
    reason="requires native CUDA, Newton Warp and Bench assets",
)
def test_native_wave():
    env = BenchmarkEnv.from_task_id(
        "3d_01_stack_blocks_three",
        num_envs=4,
        renderer="newton_warp",
        include_wrist=False,
    )
    try:
        compare(env, ((3, 0), (2, 1), (1, 2), (0, 3)))
        env.advance(render=True)
        before = snapshot(env)
        after = compare(env, ((0, 4), (1, 5)))
        for key in before:
            assert torch.equal(before[key][2:], after[key][2:]), key
    finally:
        env.close()


@pytest.mark.skipif(
    os.getenv("SENSETWIN_WAVE_CUDA") != "1",
    reason="requires native CUDA, Newton Warp and Bench assets",
)
@pytest.mark.parametrize("task,prop", [
    ("3d_04_cabinet_door_place", "cabinet"),
    ("3d_07_bimanual_fold_glasses", "glasses"),
])
def test_native_hinge_reset(task, prop):
    env = BenchmarkEnv.from_task_id(
        task, num_envs=2, renderer="newton_warp", include_cameras=False,
    )
    try:
        env.reset()
        entity = env.scene[prop]
        data = entity.data
        ids = torch.arange(2, device=env.device)
        pos = data.default_joint_pos.torch + 0.1
        vel = data.default_joint_vel.torch + 0.2
        entity.write_joint_position_to_sim_index(position=pos, env_ids=ids)
        entity.write_joint_velocity_to_sim_index(velocity=vel, env_ids=ids)
        entity.set_joint_position_target(pos)
        env.reset(env_ids=[1])
        pos[1] = data.default_joint_pos.torch[1]
        vel[1] = data.default_joint_vel.torch[1]
        torch.testing.assert_close(data.joint_pos.torch, pos)
        torch.testing.assert_close(data.joint_vel.torch, vel)
        torch.testing.assert_close(data.joint_pos_target.torch, pos)
    finally:
        env.close()
