"""Insertion geometry, release and stability (docs/02-tasks §15)."""

import math
import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.workbench_common import finish_when_held


def geometry(env):
    peg = env.scene["peg"].data
    socket = env.scene["socket"].data.root_link_pose_w.torch
    pose = peg.root_link_pose_w.torch
    delta = pose[:, :3] - socket[:, :3]
    axis = quat_to_matrix(pose[:, 3:])[:, :, 2]
    radial = delta[:, :2].norm(dim=1)
    wall_extent = (
        radial + env.cfg.peg_half_length * axis[:, :2].norm(dim=1) + env.cfg.peg_radius
    )
    return pose, peg.root_com_vel_w.torch, delta, axis, wall_extent


@warp_capturable(False)
def peg_success(env, out):
    pose, vel, delta, axis, extent = geometry(env)
    good = (
        (delta[:, :2].norm(dim=1) < env.cfg.align_xy)
        & ((delta[:, 2] - env.cfg.seat_z).abs() < env.cfg.depth_tolerance)
        & (axis[:, 2] > math.cos(math.radians(env.cfg.align_axis_deg)))
        & (extent < env.cfg.hole_radius + 0.0002)
        & (vel[:, :3].norm(dim=1) < env.cfg.success_max_object_speed)
        & (vel[:, 3:].norm(dim=1) < 0.1)
        & (env.jaw_forces().max(dim=1).values < 0.2)
    )
    from sensetwin.envs.mdp.robotiq import gripper_position_warp

    width = wp.to_torch(gripper_position_warp(env))[:, env.finger_joint_ids].mean(dim=1)
    good &= width > env.cfg.gripper_closed_q + 0.9 * (
        env.cfg.gripper_open_q - env.cfg.gripper_closed_q
    )
    tool = env.release_tool.position(env.scene["robot"].data.body_link_pose_w.torch)
    good &= tool[:, 2] - pose[:, 2] > env.cfg.release_clearance
    finish_when_held(env, out, good)


@generic_io_descriptor_warp(out_dim=18, observation_type="PegState")
@warp_capturable(False)
def peg_state(env, out):
    pose, vel, delta, axis, extent = geometry(env)
    local = pose.clone()
    local[:, :3] -= env.scene.env_origins
    force = env.jaw_forces().max(dim=1).values
    wp.to_torch(out).copy_(
        torch.cat((local, vel, delta, extent[:, None], force[:, None]), dim=1)
    )
