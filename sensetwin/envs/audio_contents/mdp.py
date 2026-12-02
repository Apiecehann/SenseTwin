"""Conservation-aware content motion and transfer milestones."""

import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.envs.audio_contents.liquid import MAX_CONTENT_PARTICLES
from sensetwin.envs.workbench_common import finish_when_held
from sensetwin.envs.audio_contents.acceptance import contents_conditions

FIELDS = (
    "lifted",
    "received_fraction",
    "retained_fraction",
    "relative_motion_m",
    "relative_speed_m_s",
    "vessel_travel_m",
    "content_speed_m_s",
    "stopped",
    "invalid",
    "particle_count",
    "vessel_reversals",
    "immersed_moving_ticks",
)
PARTICLE_OFFSET = 28 + len(FIELDS)
STATE_DIM = PARTICLE_OFFSET + 6 * MAX_CONTENT_PARTICLES


def moving_fluid_at_paddle(local_points, fluid_velocity, paddle_velocity):
    """A moving wetted face, excluding free fall and an empty paddle sweep.

    The paddle is 35 x 35 x 140 mm. A 9 mm lateral neighborhood is one
    fluid particle spacing; the lower face allows 1 mm numerical tolerance.
    """
    nearby = (local_points[:, :2].abs() < 0.0265).all(-1)
    nearby &= (local_points[:, 2] >= -0.071) & (local_points[:, 2] <= 0.07)
    if int(nearby.sum()) < 8:
        return False
    return bool(
        (paddle_velocity[:2].norm() > 0.01)
        & (fluid_velocity[nearby, :2].norm(dim=1).mean() > 0.025)
    )


@warp_capturable(False)
def contents_success(env, out):
    env.advance_contents()
    points, speed = env.content_positions, env.content_velocities
    pose = env.scene["specimen"].data.root_link_pose_w.torch[0]
    velocity = env.scene["specimen"].data.root_com_vel_w.torch[0]
    m = env.content_metrics[0]
    received = (
        ((points[:, 0] - 0.5).abs() < 0.085)
        & ((points[:, 1] - 0.1).abs() < 0.085)
        & (points[:, 2] > 0.004)
        & (points[:, 2] < 0.09)
    )
    # Actual points transformed into the measured cup frame, rather than a
    # world-space bounding box that would accept spilled points beside a tilt.
    from sensetwin.robots.kinematics import quat_to_matrix

    rotation = quat_to_matrix(pose[None, 3:])[0]
    local = (points - pose[:3]) @ rotation
    relative_speed = (
        speed
        - velocity[:3]
        - torch.linalg.cross(velocity[3:].expand_as(points), points - pose[:3])
    )
    retained = (
        (local[:, :2].abs() < 0.028).all(-1)
        & (local[:, 2] > -0.042)
        & (local[:, 2] < 0.045)
    )
    m[0] = torch.maximum(m[0], (pose[2] > 0.13).float())
    m[1] = received.float().mean()
    m[2] = retained.float().mean()
    relative_center = local.mean(0)
    if bool(m[0] > 0):
        m[3] = torch.maximum(
            m[3], (relative_center - env.initial_content_center).norm()
        )
        m[4] = torch.maximum(m[4], relative_speed.norm(dim=1).mean())
        m[5] += (pose[:3] - env.previous_vessel).norm()
        m[10] = env.reversals.update(pose[0])
    m[6] = speed.norm(dim=1).mean()
    stopped = (velocity.norm() < 0.03) & (env.content_ticks > 120)
    env.content_stopped_ticks = torch.where(
        stopped,
        env.content_stopped_ticks + 1,
        torch.zeros_like(env.content_stopped_ticks),
    )
    m[7] = (env.content_stopped_ticks > 30).float()
    finite = torch.isfinite(points).all() & torch.isfinite(speed).all()
    m[8] = torch.maximum(m[8], (~finite).float())
    m[9] = len(points)
    env.previous_vessel.copy_(pose[:3])
    mode = env.cfg.interaction
    if mode == "stir":
        env.stir_ticks += int(moving_fluid_at_paddle(local, speed, velocity))
        m[11] = env.stir_ticks
    values = {name: m[index] for index, name in enumerate(FIELDS)}
    good = torch.ones((), dtype=torch.bool, device=env.device)
    for condition in contents_conditions(mode, values).values():
        good &= condition.bool() if isinstance(condition, torch.Tensor) else condition
    finish_when_held(env, out, good.reshape(1))


@generic_io_descriptor_warp(out_dim=STATE_DIM, observation_type="AudioContentsState")
@warp_capturable(False)
def contents_state(env, out):
    result = wp.to_torch(out)
    result.zero_()
    for index, name in enumerate(("specimen", "support")):
        data = env.scene[name].data
        pose = data.root_link_pose_w.torch.clone()
        pose[:, :3] -= env.scene.env_origins
        result[:, index * 13 : index * 13 + 13] = torch.cat(
            (pose, data.root_com_vel_w.torch), dim=1
        )
    result[:, 26:28] = env.jaw_forces()
    if not hasattr(env, "content_metrics"):
        return
    result[:, 28:PARTICLE_OFFSET] = env.content_metrics
    count = len(env.content_positions)
    result[0, PARTICLE_OFFSET : PARTICLE_OFFSET + 3 * count] = (
        env.content_positions.flatten()
    )
    offset = PARTICLE_OFFSET + 3 * MAX_CONTENT_PARTICLES
    result[0, offset : offset + 3 * count] = env.content_velocities.flatten()
    env.update_contents_visual()
