"""Particle-state observations and measured deformation milestones."""

import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.sensors.tactile.backends.newton_audio_soft import MAX_PARTICLES
from sensetwin.envs.workbench_common import finish_when_held
from sensetwin.envs.audio_soft.acceptance import soft_conditions

FIELDS = (
    "compression",
    "extension",
    "twist_rad",
    "folded",
    "surface_path_m",
    "broken_fraction",
    "peak_speed_m_s",
    "invalid",
    "lifted",
    "recovered",
    "load_n",
    "particle_count",
    "centroid_travel_m",
)
PARTICLE_OFFSET = 28 + len(FIELDS)
STATE_DIM = PARTICLE_OFFSET + 6 * MAX_PARTICLES


@warp_capturable(False)
def soft_success(env, out):
    state = env.soft.state()
    q, qd = wp.to_torch(state.particle_q), wp.to_torch(state.particle_qd)
    rest = env.rest_particles
    m = env.soft_metrics[0]
    pose = env.scene["specimen"].data.root_link_pose_w.torch[0]
    local = pose[:3] - env.scene.env_origins[0]
    # The manager accumulates every sub-step's applied load, measured after that
    # sub-step's solve; a last-substep sample alone can be zero while a
    # supported contact transferred impulse earlier in the interval.
    load = wp.to_torch(env.soft.impulse)[0].clone() / (
        env.cfg.sim.dt * env.cfg.decimation
    )
    env.soft.impulse.zero_()
    m[10] = load
    m[11] = len(q)
    valid = (
        torch.isfinite(q).all()
        & (q[:, 2].min() > -0.015)
        & (qd.norm(dim=1).max() < 10.0)
    )
    valid &= torch.isfinite(pose).all() & (local[2] > -0.02) & (local[:2].norm() < 1.0)
    m[7] = torch.maximum(m[7], (~valid).float())
    m[8] = torch.maximum(m[8], (local[2] > 0.1).float())
    patch_mask = ((rest[:, :2] - local[:2]).abs() < 0.028).all(-1) & (
        rest[:, 2] > rest[:, 2].max() - 0.003
    )
    height = (
        (q[patch_mask, 2].mean() - 0.022).clamp(min=0.0)
        if bool(patch_mask.any())
        else torch.zeros((), device=env.device)
    )
    rest_height = (
        (rest[patch_mask, 2].mean() - 0.022).clamp(min=0.002)
        if bool(patch_mask.any())
        else torch.ones((), device=env.device)
    )
    mode = env.cfg.interaction
    engaged = (load > 0.05) & (env.jaw_forces()[0].min() > 0.2)
    compression = 1.0 - height / rest_height
    if mode == "latch":
        tip = rest[:, 1] < rest[:, 1].min() + 0.002
        away = (pose[:2] - rest[:, :2].mean(0)).norm() > 0.08
        clear = pose[2] - 0.03 > rest[:, 2].max() + 0.02
        stable = qd.norm(dim=1).mean() < 0.02
        if not env.latch_loaded and bool((away | clear) & stable & (load < 0.05)):
            env.latch_reference_tip.copy_(q[tip, 2].mean())
        env.latch_loaded |= bool(engaged)
        compression = (env.latch_reference_tip - q[tip, 2].mean()) / 0.02
    m[0] = torch.maximum(m[0], torch.where(engaged, compression, 0.0))
    length = q[:, 1].max() - q[:, 1].min()
    rest_length = rest[:, 1].max() - rest[:, 1].min()
    m[1] = torch.maximum(m[1], torch.where(engaged, length / rest_length - 1.0, 0.0))
    near = rest[:, 1] < rest[:, 1].min() + 0.002
    left = near & (rest[:, 0] < rest[:, 0].mean())
    right = near & ~left
    edge = q[right].mean(0) - q[left].mean(0)
    angle = torch.atan2(edge[2], edge[0]).abs()
    m[2] = torch.maximum(m[2], torch.where(engaged, angle, 0.0))
    folded = (q[near, 1].mean() > rest[:, 1].mean() + 0.02) & (q[near, 2].mean() > 0.05)
    m[3] = torch.maximum(m[3], (folded & engaged).float())
    travel = (pose[:2] - env.previous_tool[:2]).norm()
    patch = pose[:2] - q[:, :2].mean(0)
    if mode == "sheet_rub":
        travel = (patch - env.previous_patch).norm()
    on_support = (q[:, 2].min() < 0.027) & (
        (q[:, :2].mean(0) - torch.tensor((0.5, 0.08), device=env.device)).abs() < 0.16
    ).all()
    if bool(engaged & on_support):
        m[4] += travel
    env.previous_patch.copy_(patch)
    breakable = wp.to_torch(env.soft.breaking) > 0
    if bool(breakable.any()):
        m[5] = 1.0 - wp.to_torch(env.soft.active)[breakable].float().mean()
    m[6] = torch.maximum(m[6], torch.where(engaged, qd.norm(dim=1).max(), 0.0))
    m[12] = (q[:, :2].mean(0) - rest[:, :2].mean(0)).norm()
    body_clear = local[2] > 0.11
    if mode in ("soft_compress", "sheet_crumple"):
        recovered = (height > 0.8 * rest_height) & body_clear
    elif mode in ("wipe", "sheet_rub"):
        recovered = body_clear
    elif mode == "soft_stretch":
        recovered = (length / rest_length - 1.0).abs() < 0.07
    elif mode == "soft_twist":
        recovered = (angle < 0.15) & ((q[near] - rest[near]).norm(dim=1).mean() < 0.03)
    elif mode == "sheet_fold":
        recovered = (q[near] - rest[near]).norm(dim=1).mean() < 0.03
    elif mode == "sheet_drag":
        clip_velocity = env.scene["specimen"].data.root_com_vel_w.torch[0, :3]
        recovered = (qd.norm(dim=1).mean() < 0.005) & (clip_velocity.norm() < 0.005)
    elif mode == "latch":
        recovered = body_clear & (compression.abs() < 0.15)
    else:
        recovered = body_clear
    m[9] = recovered.float()
    env.previous_tool.copy_(pose[:3])
    good = torch.ones((), dtype=torch.bool, device=env.device)
    values = {name: m[index] for index, name in enumerate(FIELDS)}
    for condition in soft_conditions(mode, values).values():
        good &= condition.bool() if isinstance(condition, torch.Tensor) else condition
    finish_when_held(env, out, good.reshape(1))


@warp_capturable(False)
def soft_failure(env, out):
    wp.to_torch(out).reshape(-1).copy_(env.soft_metrics[:, 7] > 0)


@generic_io_descriptor_warp(out_dim=STATE_DIM, observation_type="AudioDeformableState")
@warp_capturable(False)
def soft_state(env, out):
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
    if not hasattr(env, "soft_metrics"):
        return
    result[:, 28:PARTICLE_OFFSET] = env.soft_metrics
    state = env.soft.state()
    count = env.soft.count
    result[0, PARTICLE_OFFSET : PARTICLE_OFFSET + 3 * count] = wp.to_torch(
        state.particle_q
    ).flatten()
    result[
        0,
        PARTICLE_OFFSET
        + 3 * MAX_PARTICLES : PARTICLE_OFFSET
        + 3 * MAX_PARTICLES
        + 3 * count,
    ] = wp.to_torch(state.particle_qd).flatten()
    env.update_particle_visual()
