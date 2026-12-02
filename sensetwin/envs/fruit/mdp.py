"""Live blade-plane gating and settled piece acceptance (docs/02-tasks §14)."""

import math

import torch
import warp as wp

from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.fruit.geometry import CENTROIDS, PLANES
from sensetwin.envs.workbench_common import finish_when_held


def plane_aim(env, index):
    ref = env.scene[f"piece_{index + 1}"].data.root_link_pose_w.torch
    a, b = CENTROIDS[index : index + 2]
    local = torch.tensor(
        (PLANES[index], (a[1] + b[1]) / 2, (a[2] + b[2]) / 2), device=env.device
    )
    offset = local - torch.tensor(b, device=env.device)
    return ref[:, :3] + torch.einsum("nij,j->ni", quat_to_matrix(ref[:, 3:]), offset)


def cut_candidates(env):
    knife = env.scene["knife"].data.root_link_pose_w.torch
    rotation = quat_to_matrix(knife[:, 3:])
    edges = knife[:, None, :3] + torch.einsum("nij,kj->nki", rotation, env.edge_local)
    normal = rotation[:, :, 2]
    pressing = env.scene["knife"].data.root_com_vel_w.torch[:, 2] < env.cfg.press_vz_max
    slow = torch.stack(
        [
            env.scene[f"piece_{i}"].data.root_com_vel_w.torch[:, :3].norm(dim=-1)
            < env.cfg.food_settle_speed
            for i in range(8)
        ],
        dim=1,
    ).all(dim=1)
    hits = []
    for i in range(7):
        ref = env.scene[f"piece_{i + 1}"].data.root_link_pose_w.torch
        r = quat_to_matrix(ref[:, 3:])
        aim = plane_aim(env, i)
        nearest = (edges[:, :, :2] - aim[:, None, :2]).norm(dim=-1).argmin(dim=1)
        point = edges[torch.arange(env.num_envs, device=env.device), nearest]
        local = torch.einsum("nij,nj->ni", r.transpose(1, 2), point - aim)
        aligned = (normal * r[:, :, 0]).sum(dim=-1).abs() > math.cos(
            math.radians(env.cfg.blade_alignment_deg)
        )
        depth = torch.maximum(
            aim[:, 2] - env.cfg.depth_past_center,
            torch.full_like(aim[:, 2], env.cfg.board_top + 0.0015),
        )
        near_flesh = (point[:, :2] - aim[:, :2]).norm(dim=-1) < env.cfg.flesh_radius
        hit = (
            near_flesh
            & (local[:, 0].abs() < env.cfg.plane_tolerance)
            & (local[:, 1].abs() < env.cfg.flesh_radius)
            & (point[:, 2] < depth)
            & (point[:, 2] >= env.cfg.board_top - 0.003)
            & aligned
            & pressing
            & slow
        )
        hits.append(hit)
    return torch.stack(hits, dim=1)


@warp_capturable(False)
def fruit_success(env, out):
    if not hasattr(env, "cut"):
        wp.to_torch(out).fill_(False)
        return
    fresh = cut_candidates(env) & ~env.cut
    for index in range(7):
        ids = fresh[:, index].nonzero(as_tuple=False).flatten()
        if ids.numel():
            env.welds.set_enabled(f"cut_{index}", False, env_ids=ids.tolist())
            env.cut[ids, index] = True
    contained = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    settled = contained.clone()
    for i in range(8):
        asset = env.scene[f"piece_{i}"]
        p = asset.data.root_link_pose_w.torch[:, :3] - env.scene.env_origins
        contained &= (
            (p[:, 0] > 0.275)
            & (p[:, 0] < 0.725)
            & (p[:, 1] > -0.05)
            & (p[:, 1] < 0.23)
            & (p[:, 2] > 0.02)
        )
        settled &= (
            asset.data.root_com_vel_w.torch[:, :3].norm(dim=-1)
            < env.cfg.success_max_object_speed
        )
    finish_when_held(env, out, env.cut.all(dim=1) & contained & settled)


@generic_io_descriptor_warp(out_dim=124, observation_type="CuttingState")
@warp_capturable(False)
def fruit_state(env, out):
    rows = []
    for name in ("knife", *(f"piece_{i}" for i in range(8))):
        asset = env.scene[name]
        p = asset.data.root_link_pose_w.torch.clone()
        p[:, :3] -= env.scene.env_origins
        rows.extend((p, asset.data.root_com_vel_w.torch))
    cut = getattr(env, "cut", torch.zeros((env.num_envs, 7), device=env.device))
    rows.append(cut.float())
    wp.to_torch(out).copy_(torch.cat(rows, dim=1))
