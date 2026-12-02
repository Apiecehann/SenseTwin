"""Relative body rotation and axial motion, with no weld (docs/02-tasks §15)."""

import math
import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.mdp.robotiq import gripper_position_warp
from sensetwin.envs.workbench_common import finish_when_held


def measured(env):
    leg = env.scene["leg_0"].data
    top = env.scene["tabletop"].data.root_link_pose_w.torch
    pose = leg.root_link_pose_w.torch
    inv = quat_to_matrix(top[:, 3:]).transpose(1, 2)
    delta = torch.einsum("nij,nj->ni", inv, pose[:, :3] - env.leg_target(0))
    r = inv @ quat_to_matrix(pose[:, 3:])
    yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
    return delta, r, yaw, leg.root_com_vel_w.torch


@warp_capturable(False)
def thread_success(env, out):
    delta, r, yaw, vel = measured(env)
    inc = torch.atan2(torch.sin(yaw - env.last_yaw), torch.cos(yaw - env.last_yaw))
    near = (delta[:, :2].norm(dim=1) < 0.005) & (r[:, 2, 2] > math.cos(math.radians(5)))
    env.turns[:, 0] += torch.where(near & (delta[:, 2] < 0.04), -inc, 0)
    env.last_yaw.copy_(yaw)
    entering = near & (delta[:, 2] < env.cfg.thread_entry_z) & ~env.entered
    env.entry_z[entering] = delta[entering, 2]
    env.entry_turn[entering] = env.turns[entering, 0]
    env.entered |= entering
    advanced = (
        env.entered
        & near
        & ((env.turns[:, 0] - env.entry_turn) >= env.cfg.forward_turn)
        & ((env.entry_z - delta[:, 2]) >= env.cfg.minimum_advance)
    )
    expected_advance = (env.turns[:, 0] - env.entry_turn) * 0.002 / (2 * math.pi)
    advanced &= (
        (env.entry_z - delta[:, 2]) - expected_advance
    ).abs() < env.cfg.lead_tolerance
    fresh = advanced & ~env.engaged
    env.engaged_z[fresh] = delta[fresh, 2]
    env.engagement_lead_error[fresh] = (env.entry_z - delta[:, 2] - expected_advance)[
        fresh
    ]
    env.engaged |= advanced
    width = wp.to_torch(gripper_position_warp(env))[:, env.finger_joint_ids].mean(dim=1)
    released = width > env.cfg.gripper_closed_q + 0.9 * (
        env.cfg.gripper_open_q - env.cfg.gripper_closed_q
    )
    held = (
        env.engaged
        & released
        & (env.jaw_forces().max(dim=1).values < 0.2)
        & (env.hand_forces().max(dim=1).values < 0.2)
        & near
        & ((delta[:, 2] - env.engaged_z).abs() < 0.0007)
        & (vel.norm(dim=1) < 0.03)
    )
    env.retain_ticks.copy_(torch.where(held, env.retain_ticks + 1, 0))
    env.retained |= env.retain_ticks >= round(
        env.cfg.retained_hold_s / (env.cfg.sim.dt * env.cfg.decimation)
    )
    removed = (
        (delta[:, 2] > 0.08)
        & (env.turns[:, 0] < env.entry_turn + 0.3)
        & (vel[:, :3].norm(dim=1) < 0.02)
    )
    finish_when_held(env, out, env.retained & removed)


@generic_io_descriptor_warp(out_dim=34, observation_type="ThreadCycleState")
@warp_capturable(False)
def thread_state(env, out):
    rows = []
    for name in ("leg_0", "tabletop"):
        data = env.scene[name].data
        pose = data.root_link_pose_w.torch.clone()
        pose[:, :3] -= env.scene.env_origins
        rows.extend((pose, data.root_com_vel_w.torch))
    z = torch.zeros(env.num_envs, device=env.device)
    turn = getattr(env, "turns", z[:, None])[:, 0]
    rows.append(
        torch.stack(
            [turn]
            + [
                getattr(env, n, z)
                for n in (
                    "entry_z",
                    "entry_turn",
                    "engaged_z",
                    "entered",
                    "engaged",
                    "retained",
                    "engagement_lead_error",
                )
            ],
            dim=1,
        )
    )
    wp.to_torch(out).copy_(torch.cat(rows, dim=1))
