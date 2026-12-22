"""Read poses in the coordinate frame used by the task."""

import numpy as np
import torch


def _world_pose(ctx, name: str) -> torch.Tensor:
    poses = ctx.scene[name].data.root_link_pose_w.torch
    return poses[int(getattr(ctx, "env_id", 0))]


def _task_positions(ctx, point: torch.Tensor) -> torch.Tensor:
    origins = getattr(ctx.scene, "env_origins", None)
    # Scripted controllers combine these points with world-space servo poses.
    # Policy predicates compare them to local episode targets from reset.
    if origins is not None and not getattr(ctx, "scripted", False):
        point = point - origins[int(getattr(ctx, "env_id", 0))]
    return point


def task_poses(ctx, names: tuple[str, ...]) -> np.ndarray:
    poses = torch.stack([_world_pose(ctx, name) for name in names]).detach()
    poses[:, :3] = _task_positions(ctx, poses[:, :3])
    return poses.cpu().numpy().astype(np.float64)


def obj_pos(ctx, name: str) -> np.ndarray:
    point = _task_positions(ctx, _world_pose(ctx, name)[:3])
    return point.detach().cpu().numpy().astype(np.float64)


def obj_quat_xyzw(ctx, name: str) -> np.ndarray:
    quat = _world_pose(ctx, name)[3:7]
    return quat.detach().cpu().numpy().astype(np.float64)
