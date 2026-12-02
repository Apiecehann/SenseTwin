"""Open and close milestones from the passive slider (docs/02-tasks §15)."""

import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.envs.mdp.robotiq import gripper_position_warp
from sensetwin.envs.workbench_common import finish_when_held


@warp_capturable(False)
def drawer_success(env, out):
    data = env.scene["drawer"].data
    q, v = data.joint_pos.torch[:, 0], data.joint_vel.torch[:, 0]
    env.invalid |= (q < -0.123) | (q > 0.003)
    env.open_ticks.copy_(
        torch.where(q <= -env.cfg.open_distance, env.open_ticks + 1, 0)
    )
    env.opened |= env.open_ticks >= 15
    width = wp.to_torch(gripper_position_warp(env))[:, env.finger_joint_ids].mean(dim=1)
    released = (
        width
        > env.cfg.gripper_closed_q
        + 0.9 * (env.cfg.gripper_open_q - env.cfg.gripper_closed_q)
    ) & (env.jaw_forces().max(dim=1).values < 0.2)
    finish_when_held(
        env,
        out,
        env.opened
        & (q.abs() < env.cfg.closed_tolerance)
        & (v.abs() < env.cfg.success_max_object_speed)
        & released
        & ~env.invalid,
    )


@generic_io_descriptor_warp(out_dim=8, observation_type="DrawerState")
@warp_capturable(False)
def drawer_state(env, out):
    data = env.scene["drawer"].data
    q, v = data.joint_pos.torch[:, 0], data.joint_vel.torch[:, 0]
    base = data.root_link_pose_w.torch[:, :3] - env.scene.env_origins
    z = torch.zeros_like(q)
    wp.to_torch(out).copy_(
        torch.cat(
            (
                base,
                torch.stack(
                    (
                        q,
                        v,
                        env.jaw_forces().max(dim=1).values,
                        getattr(env, "opened", z),
                        getattr(env, "invalid", z),
                    ),
                    dim=1,
                ),
            ),
            dim=1,
        )
    )
