"""Measured angular motion, never joint targets, establishes success."""

import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.envs.workbench_common import finish_when_held


@warp_capturable(False)
def hinge_success(env, out):
    data = env.scene["hinge"].data
    q, v = data.joint_pos.torch[:, 0], data.joint_vel.torch[:, 0]
    env.invalid |= ~torch.isfinite(q) | (q < -1.52) | (q > 0.04)
    env.open_ticks.copy_(torch.where(q < -env.cfg.open_angle, env.open_ticks + 1, 0))
    env.opened |= env.open_ticks >= 15
    width = env.scene["robot"].data.joint_pos.torch[:, env.finger_joint_ids].mean(-1)
    free = (width > 0.034) & (env.jaw_forces().max(-1).values < 0.2)
    finish_when_held(
        env,
        out,
        env.opened
        & (q.abs() < env.cfg.closed_tolerance)
        & (v.abs() < 0.04)
        & free
        & ~env.invalid,
    )


@generic_io_descriptor_warp(out_dim=8, observation_type="HingeState")
@warp_capturable(False)
def hinge_state(env, out):
    data = env.scene["hinge"].data
    q = data.joint_pos.torch[:, 0]
    zero = torch.zeros_like(q)
    wp.to_torch(out).copy_(
        torch.cat(
            (
                data.root_link_pose_w.torch[:, :3] - env.scene.env_origins,
                torch.stack(
                    (
                        q,
                        data.joint_vel.torch[:, 0],
                        env.jaw_forces().max(-1).values,
                        getattr(env, "opened", zero),
                        getattr(env, "invalid", zero),
                    ),
                    dim=1,
                ),
            ),
            dim=1,
        )
    )
