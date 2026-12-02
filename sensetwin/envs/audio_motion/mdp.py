"""Motion acceptance from simulated states, never controller phase."""

import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.envs.workbench_common import finish_when_held
from sensetwin.envs.audio_motion.acceptance import motion_conditions
from sensetwin.robots.kinematics import quat_to_matrix

FIELDS = (
    "lifted",
    "released",
    "bounces",
    "surface_path_m",
    "rotation_rad",
    "rebound_height_m",
    "receiver_travel_m",
    "invalid",
)


@warp_capturable(False)
def motion_success(env, out):
    body = env.scene["specimen"].data
    pose, velocity = body.root_link_pose_w.torch, body.root_com_vel_w.torch
    support = env.scene["support"].data.root_link_pose_w.torch
    m = env.motion
    env.normal_force.copy_(env.pair_force.read())
    local = pose[:, :3] - env.scene.env_origins
    m[:, 0] = torch.maximum(m[:, 0], (local[:, 2] > 0.12).float())
    tool = env.release_tool.position(env.scene["robot"].data.body_link_pose_w.torch)
    free = (env.robot_pair_force.read() < 0.05) & (
        (tool - pose[:, :3]).norm(dim=1) > 0.10
    )
    jaw_width = (
        env.scene["robot"].data.joint_pos.torch[:, env.finger_joint_ids].mean(-1)
    )
    opened = (jaw_width > 0.034) & (env.jaw_forces().max(-1).values < 0.2)
    new_release = opened & (m[:, 0] > 0) & (m[:, 1] == 0)
    env.release_position[new_release] = pose[new_release, :3]
    m[:, 1] = torch.maximum(m[:, 1], (opened & (m[:, 0] > 0)).float())
    contact = env.normal_force > 0.05
    if env.cfg.interaction == "roll":
        # Support geometry is sampled independently of the last solver force:
        # the contact solver can report zero at the end of a supported step.
        contact = (pose[:, 2] - support[:, 2] - 0.035).abs() < 0.004
        contact &= (
            (pose[:, :2] - support[:, :2]).abs()
            < torch.tensor((0.18, 0.22), device=env.device)
        ).all(-1)
    elif env.cfg.interaction == "roll_ramp":
        ramp = torch.einsum("bi,bij->bj", pose[:, :3] - support[:, :3],
                            quat_to_matrix(support[:, 3:]))
        contact &= (ramp[:, 2] - .036).abs() < .004
        contact &= (ramp[:, :2].abs() < torch.tensor((.11, .15), device=env.device)).all(-1)
        contact &= m[:, 1] > 0
    delta = (pose[:, :2] - env.prev_pose[:, :2]).norm(dim=1)
    qdot = (pose[:, 3:] * env.prev_pose[:, 3:]).sum(-1).abs().clamp(0, 1)
    rotation = 2 * torch.acos(qdot)
    valid_rotation = (
        contact if env.cfg.interaction in ("spin", "roll_ramp") else torch.ones_like(contact)
    )
    m[:, 3] += torch.where(contact, delta, 0.0)
    m[:, 4] += torch.where(valid_rotation, rotation, 0.0)
    env.was_falling |= (m[:, 1] > 0) & (velocity[:, 2] < -0.08)
    rebound = env.was_falling & (velocity[:, 2] > 0.04)
    m[:, 2] += rebound.float()
    env.was_falling &= ~rebound
    m[:, 5] = torch.maximum(
        m[:, 5],
        torch.where(
            (m[:, 2] > 0) & (velocity[:, 2] > 0), (local[:, 2] - 0.05).clamp(min=0), 0.0
        ),
    )
    m[:, 6] = (support[:, :3] - env.initial_support).norm(dim=1)
    m[:, 7] = torch.maximum(
        m[:, 7],
        (
            (~torch.isfinite(pose).all(-1))
            | (local[:, 2] < -0.02)
            | (local[:, 1].abs() > 0.45)
        ).float(),
    )
    values = {name: m[:, i] for i, name in enumerate(FIELDS)}
    values.update(
        free=free,
        withdrawn=tool[:, 2] - pose[:, 2] > .13,
        height_m=local[:, 2],
        y_m=local[:, 1],
        speed_m_s=velocity[:, :3].norm(dim=1),
        rolling_ratio=0.03 * m[:, 4] / m[:, 3].clamp(min=1e-6),
    )
    good = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for condition in motion_conditions(env.cfg.interaction, values).values():
        good &= condition
    env.prev_pose.copy_(pose)
    env.prev_vz.copy_(velocity[:, 2])
    finish_when_held(env, out, good & (m[:, 7] == 0))


@generic_io_descriptor_warp(out_dim=37, observation_type="AudioMotionState")
@warp_capturable(False)
def motion_state(env, out):
    values = []
    for name in ("specimen", "support"):
        data = env.scene[name].data
        pose = data.root_link_pose_w.torch.clone()
        pose[:, :3] -= env.scene.env_origins
        values.extend((pose, data.root_com_vel_w.torch))
    m = getattr(env, "motion", torch.zeros((env.num_envs, 8), device=env.device))
    load = getattr(env, "normal_force", torch.zeros(env.num_envs, device=env.device))
    wp.to_torch(out).copy_(
        torch.cat((*values, env.jaw_forces(), m, load[:, None]), dim=1)
    )
