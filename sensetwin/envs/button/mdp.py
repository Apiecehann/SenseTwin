"""Actual spring displacement and complete press-release acceptance (docs/02-tasks §15)."""

import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.envs.workbench_common import finish_when_held


def joint_state(env):
    data = env.scene["button"].data
    return data.joint_pos.torch[:, 0], data.joint_vel.torch[:, 0]


@warp_capturable(False)
def button_success(env, out):
    q, v = joint_state(env)
    env.invalid |= (q < -0.022) | (q > 0.002)
    env.press_ticks.copy_(
        torch.where(q <= -env.cfg.press_depth, env.press_ticks + 1, 0)
    )
    dt = env.cfg.sim.dt * env.cfg.decimation
    env.pressed |= env.press_ticks >= round(env.cfg.press_hold_s / dt)
    released = env.jaw_forces().max(dim=1).values < 0.2
    good = (
        env.pressed
        & (q.abs() < env.cfg.return_tolerance)
        & (v.abs() < env.cfg.success_max_object_speed)
        & released
        & ~env.invalid
    )
    finish_when_held(env, out, good)


@generic_io_descriptor_warp(out_dim=9, observation_type="ButtonState")
@warp_capturable(False)
def button_state(env, out):
    q, v = joint_state(env)
    base = (
        env.scene["button"].data.root_link_pose_w.torch[:, :3] - env.scene.env_origins
    )
    pressed = getattr(env, "pressed", torch.zeros_like(q))
    invalid = getattr(env, "invalid", torch.zeros_like(q))
    force = env.jaw_forces().max(dim=1).values
    wp.to_torch(out).copy_(
        torch.cat(
            (
                base,
                torch.stack((q, v, -180 * q - 2 * v, force, pressed, invalid), dim=1),
            ),
            dim=1,
        )
    )
