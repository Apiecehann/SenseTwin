"""Seat, thread rotation, unique attachment and release (docs/02-tasks §14)."""

import math

import torch
import warp as wp

from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.sim.backends.newton_welds import relative_pose
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.workbench_common import finish_when_held


def leg_target(env, index):
    top = env.scene["tabletop"].data.root_link_pose_w.torch
    x, y = env.cfg.stud_slots[index]
    local = torch.tensor((x, y, 0.0), device=env.device)
    return top[:, :3] + torch.einsum("nij,j->ni", quat_to_matrix(top[:, 3:]), local)


@warp_capturable(False)
def table_success(env, out):
    if not hasattr(env, "attached"):
        wp.to_torch(out).fill_(False)
        return
    top = env.scene["tabletop"].data.root_link_pose_w.torch
    rotation = quat_to_matrix(top[:, 3:])
    all_good = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for index in range(4):
        asset = env.scene[f"leg_{index}"]
        pose = asset.data.root_link_pose_w.torch
        local = torch.einsum(
            "nij,nj->ni", rotation.transpose(1, 2), pose[:, :3] - leg_target(env, index)
        )
        r = rotation.transpose(1, 2) @ quat_to_matrix(pose[:, 3:])
        yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        increment = torch.atan2(
            torch.sin(yaw - env.last_yaw[:, index]),
            torch.cos(yaw - env.last_yaw[:, index]),
        )
        aligned = (local[:, :2].norm(dim=-1) < env.cfg.align_xy) & (
            r[:, 2, 2] > math.cos(math.radians(env.cfg.align_axis_deg))
        )
        env.turns[:, index] += torch.where(
            aligned & (local[:, 2] < 0.06) & ~env.attached[:, index], -increment, 0.0
        )
        env.last_yaw[:, index] = yaw
        slow = (
            asset.data.root_com_vel_w.torch[:, :3].norm(dim=-1)
            < env.cfg.success_max_object_speed
        )
        seated = (
            aligned & (local[:, 2] <= env.cfg.seat_z) & (local[:, 2] >= -0.003) & slow
        )
        engage = (
            seated
            & (local[:, 2] <= env.cfg.seat_z - 0.0001)
            & (env.turns[:, index] >= env.cfg.minimum_thread_turn)
            & ~env.attached[:, index]
        )
        ids = engage.nonzero(as_tuple=False).flatten()
        if ids.numel():
            env.welds.set_enabled(
                f"leg_{index}",
                True,
                env_ids=ids.tolist(),
                relative_poses=relative_pose(top[ids], pose[ids]),
            )
            env.attached[ids, index] = True
        all_good &= seated & env.attached[:, index]
    from sensetwin.envs.mdp.robotiq import gripper_position_warp

    width = wp.to_torch(gripper_position_warp(env))[:, env.finger_joint_ids].mean(
        dim=-1
    )
    released = width >= env.cfg.gripper_closed_q + 0.9 * (
        env.cfg.gripper_open_q - env.cfg.gripper_closed_q
    )
    finish_when_held(env, out, all_good & released)


@generic_io_descriptor_warp(out_dim=74, observation_type="TableAssemblyState")
@warp_capturable(False)
def table_state(env, out):
    rows = []
    for name in ("tabletop", *(f"leg_{i}" for i in range(4))):
        asset = env.scene[name]
        p = asset.data.root_link_pose_w.torch.clone()
        p[:, :3] -= env.scene.env_origins
        rows.extend((p, asset.data.root_com_vel_w.torch))
    rows.append(
        getattr(
            env, "attached", torch.zeros((env.num_envs, 4), device=env.device)
        ).float()
    )
    rows.append(
        getattr(env, "turns", torch.zeros((env.num_envs, 4), device=env.device))
    )
    active = getattr(env, "active_leg", torch.zeros(env.num_envs, device=env.device))
    rows.append(active[:, None].float())
    wp.to_torch(out).copy_(torch.cat(rows, dim=1))
