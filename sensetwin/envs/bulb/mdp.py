"""Physical state predicates for the threaded bulb (docs/02-tasks §14)."""

import math

import torch
import warp as wp

from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable


@warp_capturable(False)
def threaded_success(env, out):
    bulb = env.scene["bulb"].data.root_link_pose_w.torch
    socket = env.scene["socket"].data.root_link_pose_w.torch
    delta = bulb[:, :3] - socket[:, :3]
    q = bulb[:, 3:7]
    upright = 1 - 2 * (q[:, 0].square() + q[:, 1].square())
    yaw = torch.atan2(
        2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),
        1 - 2 * (q[:, 1].square() + q[:, 2].square()),
    )
    near = (delta[:, :2].norm(dim=-1) <= env.cfg.align_xy) & (delta[:, 2] < 0.048)
    tilted = upright < math.cos(math.radians(env.cfg.align_axis_deg))
    increment = torch.atan2(
        torch.sin(yaw - env._last_yaw), torch.cos(yaw - env._last_yaw)
    )
    env._thread_turn.add_(torch.where(near & ~tilted, -increment, 0.0))
    env._last_yaw.copy_(yaw)
    # Bound the seat from below as well: a fallen-through bulb is not assembled.
    seated = near & ~tilted & (delta[:, 2] <= env.cfg.seat_z) & (delta[:, 2] >= 0.015)
    turned = env._thread_turn >= env.cfg.minimum_thread_turn
    speed = env.scene["bulb"].data.root_com_vel_w.torch[:, :3].norm(dim=-1)
    angular_speed = env.scene["bulb"].data.root_com_vel_w.torch[:, 3:].norm(dim=-1)
    from sensetwin.envs.mdp.robotiq import gripper_position_warp

    width = wp.to_torch(gripper_position_warp(env))[:, env.finger_joint_ids].mean(
        dim=-1
    )
    release_width = env.cfg.gripper_closed_q + 0.9 * (
        env.cfg.gripper_open_q - env.cfg.gripper_closed_q
    )
    good = (
        seated
        & turned
        & (speed < env.cfg.success_max_object_speed)
        & (angular_speed < env.cfg.success_max_angular_speed)
        & (width >= release_width)
    )
    env._hold_torch.copy_(torch.where(good, env._hold_torch + 1, 0))
    env._step_count_torch.add_(1)
    passed = env._hold_torch >= env.cfg.episode.success_hold_steps(
        env.cfg.sim.dt * env.cfg.decimation
    )
    first = passed & (env._first_success_torch < 0)
    env._first_success_torch[first] = env._step_count_torch[first]
    wp.to_torch(out).reshape(-1).copy_(passed)


@generic_io_descriptor_warp(out_dim=1, observation_type="ThreadProgress")
@warp_capturable(False)
def thread_progress(env, out):
    wp.to_torch(out).reshape(-1).copy_(env._thread_turn)
