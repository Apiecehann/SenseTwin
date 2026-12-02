"""Measured pushing state and acceptance (docs/02-tasks §15)."""

import math
import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.workbench_common import finish_when_held


def measurements(env):
    block = env.scene["block"].data
    pose = block.root_link_pose_w.torch
    velocity = block.root_com_vel_w.torch
    rotation = quat_to_matrix(pose[:, 3:])
    yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
    error = (pose[:, :2] - env._reference_pos_torch[:, :2]).norm(dim=1)
    z = pose[:, 2] - env.scene.env_origins[:, 2]
    return pose, velocity, error, yaw, rotation[:, 2, 2], z


@warp_capturable(False)
def push_success(env, out):
    pose, velocity, error, yaw, up, z = measurements(env)
    env.invalid |= (z > 0.06) | (z < 0.0)
    released = env.jaw_forces().max(dim=1).values < 0.2
    good = (
        (error <= env.cfg.goal_tolerance)
        & (yaw.abs() <= math.radians(env.cfg.yaw_tolerance_deg))
        & (up > 0.98)
        & (z > 0.017)
        & (z < 0.023)
        & (velocity[:, :3].norm(dim=1) < env.cfg.success_max_object_speed)
        & (velocity[:, 3:].norm(dim=1) < 0.1)
        & released
        & ~env.invalid
    )
    finish_when_held(env, out, good)


@generic_io_descriptor_warp(out_dim=18, observation_type="PushState")
@warp_capturable(False)
def push_state(env, out):
    body = env.scene["block"].data
    pose = body.root_link_pose_w.torch.clone()
    pose[:, :3] -= env.scene.env_origins
    goal = (
        getattr(env, "_reference_pos_torch", env.scene.env_origins)
        - env.scene.env_origins
    )
    force = env.jaw_forces().max(dim=1).values[:, None]
    invalid = getattr(env, "invalid", torch.zeros(env.num_envs, device=env.device))
    wp.to_torch(out).copy_(
        torch.cat(
            (pose, body.root_com_vel_w.torch, goal, force, invalid[:, None]), dim=1
        )
    )
