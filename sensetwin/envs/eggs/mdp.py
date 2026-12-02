"""Three distinct seats and a closed, settled lid (docs/02-tasks §14)."""

import math

import torch
import warp as wp

from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.workbench_common import finish_when_held


def packing_state(env):
    poses = torch.stack(
        [env.scene[f"egg_{i}"].data.root_link_pose_w.torch for i in range(3)], dim=1
    )
    speeds = torch.stack(
        [
            env.scene[f"egg_{i}"].data.root_com_vel_w.torch[:, :3].norm(dim=-1)
            for i in range(3)
        ],
        dim=1,
    )
    carton = env.scene["carton"]
    base = carton.data.body_link_pose_w.torch[:, env.carton_body_id]
    rotation = quat_to_matrix(base[:, 3:])
    local = torch.einsum(
        "nij,nej->nei", rotation.transpose(1, 2), poses[:, :, :3] - base[:, None, :3]
    )
    axis = quat_to_matrix(poses[:, :, 3:].reshape(-1, 4))[:, :, 2].reshape(
        env.num_envs, 3, 3
    )
    up = torch.einsum("nij,nej->nei", rotation.transpose(1, 2), axis)[:, :, 2].abs()
    pockets = torch.tensor(
        env.cfg.cavity_centers, device=env.device, dtype=torch.float32
    )
    close = (local[:, :, None, :2] - pockets[None, None]).norm(
        dim=-1
    ) <= env.cfg.seat_xy_tolerance
    valid = (
        (local[:, :, 2] >= env.cfg.seat_z_range[0])
        & (local[:, :, 2] <= env.cfg.seat_z_range[1])
        & (up >= math.cos(math.radians(env.cfg.egg_tilt_max_deg)))
        & (speeds < env.cfg.success_max_object_speed)
    )
    candidates = close & valid[:, :, None]
    occupied = candidates.any(dim=1).sum(dim=1)
    seated = candidates.any(dim=2).sum(dim=1)
    lid = carton.data.joint_pos.torch[:, env.lid_joint_id]
    lid_speed = carton.data.joint_vel.torch[:, env.lid_joint_id].abs()
    return occupied, seated, lid, lid_speed, speeds.max(dim=1).values


@warp_capturable(False)
def egg_success(env, out):
    occupied, seated, lid, lid_speed, speed = packing_state(env)
    good = (
        (occupied >= 3)
        & (seated >= 3)
        & (lid.abs() <= math.radians(env.cfg.lid_closed_deg))
        & (lid_speed < env.cfg.lid_speed_max)
        & (speed < env.cfg.success_max_object_speed)
    )
    finish_when_held(env, out, good)


@generic_io_descriptor_warp(out_dim=45, observation_type="PackingState")
@warp_capturable(False)
def egg_state(env, out):
    rows = []
    for i in range(3):
        asset = env.scene[f"egg_{i}"]
        pose = asset.data.root_link_pose_w.torch.clone()
        pose[:, :3] -= env.scene.env_origins
        rows.extend((pose, asset.data.root_com_vel_w.torch))
    carton = env.scene["carton"]
    joint = carton.find_joints(["RevoluteJoint_4compartmenteggcartons_up"])[0][0]
    goal = (
        getattr(env, "_reference_pos_torch", env.scene.env_origins)
        - env.scene.env_origins
    )
    target = getattr(
        env, "_target_slot_torch", torch.zeros(env.num_envs, device=env.device)
    )
    rows.extend(
        (
            carton.data.joint_pos.torch[:, joint : joint + 1],
            carton.data.joint_vel.torch[:, joint : joint + 1],
            goal,
            target[:, None].float(),
        )
    )
    wp.to_torch(out).copy_(torch.cat(rows, dim=1))
