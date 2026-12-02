"""Measured rigid interaction milestones, never controller commands (§17 of docs/02-tasks)."""

import torch
import warp as wp

from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.workbench_common import finish_when_held


def geometry(env):
    specimen = env.scene["specimen"].data
    pose = specimen.root_link_pose_w.torch
    support = env.scene["support"].data.root_link_pose_w.torch
    relative = pose[:, :3] - support[:, :3]
    vertical_extent = (
        quat_to_matrix(pose[:, 3:])[:, 2].abs().sum(-1) * env.cfg.specimen_half_size
    )
    gap = relative[:, 2] - vertical_extent - env.cfg.support_half_height
    within = (relative[:, :2].abs() < 0.105).all(dim=1)
    near = within & (gap.abs() < env.cfg.contact_tolerance)
    return pose, specimen.root_com_vel_w.torch, support, relative, gap, near


@warp_capturable(False)
def audio_success(env, out):
    pose, vel, support, relative, gap, near = geometry(env)
    proximity = near.clone()
    env.normal_force.copy_(env.pair_force.read())
    near &= env.normal_force > 0.05
    local = pose[:, :3] - env.scene.env_origins
    env.invalid |= (
        ~torch.isfinite(pose).all(dim=1)
        | ~torch.isfinite(vel).all(dim=1)
        | (local[:, 2] < -0.005)
        | (local[:, 2] > 0.75)
        | (local[:, 1].abs() > 0.39)
    )
    env.lifted |= local[:, 2] > env.cfg.specimen_half_size + env.cfg.minimum_lift
    env.separated |= env.lifted & (gap > 0.02)
    hit = near & env.separated & env.lifted
    env.impacts += hit.to(torch.int32)
    env.separated &= ~near
    travel = (relative[:, :2] - env.previous_relative[:, :2]).norm(dim=1)
    # A control interval is supported when its endpoint remains on the surface
    # and solved load exists at either endpoint. Never bridge an air interval.
    env.slide_distance += torch.where(
        proximity & (near | env.contact) & env.lifted, travel, 0.0
    )
    env.previous_relative.copy_(relative)
    env.contact.copy_(near)
    if env.cfg.interaction == "place":
        tool = env.release_tool.position(env.scene["robot"].data.body_link_pose_w.torch)
        completed = (
            near
            & (env.impacts > 0)
            & (vel[:, :3].norm(dim=1) < env.cfg.success_max_object_speed)
            & (vel[:, 3:].norm(dim=1) < 0.15)
            & (env.jaw_forces().max(dim=1).values < 0.2)
            & (tool[:, 2] - pose[:, 2] > 0.13)
        )
    else:
        milestone = (
            env.impacts >= env.cfg.required_impacts
            if env.cfg.interaction == "tap"
            else env.slide_distance >= env.cfg.minimum_slide
        )
        completed = milestone & (gap > env.cfg.withdrawal_height)
    finish_when_held(env, out, completed & env.lifted & ~env.invalid)


@generic_io_descriptor_warp(out_dim=28, observation_type="AudioPhysicalState")
@warp_capturable(False)
def audio_state(env, out):
    pose, velocity, support, *_ = geometry(env)
    local, receiver = pose.clone(), support.clone()
    local[:, :3] -= env.scene.env_origins
    receiver[:, :3] -= env.scene.env_origins
    zero = torch.zeros(env.num_envs, device=env.device)
    history = [
        getattr(env, name, zero).to(torch.float32)[:, None]
        for name in ("lifted", "impacts", "slide_distance", "contact", "invalid")
    ]
    force = getattr(env, "normal_force", zero)[:, None]
    wp.to_torch(out).copy_(
        torch.cat((local, velocity, receiver, env.jaw_forces(), *history, force), dim=1)
    )
