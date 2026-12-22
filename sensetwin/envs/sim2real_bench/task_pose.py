"""Read poses in the coordinate frame used by the task."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch


_snapshots = ContextVar("bench_score_poses", default=None)


@contextmanager
def scoring_poses():
    """Share a lazy snapshot just for this synchronous scoring pass."""
    token = _snapshots.set({})
    try:
        yield
    finally:
        _snapshots.reset(token)


def _root_poses(scene):
    for name in getattr(scene, "benchmark_entity_names", ()):
        data = getattr(scene[name], "data", None)
        root = getattr(data, "root_link_pose_w", None)
        if root is not None:
            yield name, root.torch


def _snapshot(scene):
    roots = dict(_root_poses(scene))
    if not roots:
        return {}
    poses = torch.stack(tuple(roots.values())).detach()
    origins = getattr(scene, "env_origins", None)
    if origins is not None:
        poses[..., :3] -= origins
    rows = poses.cpu().numpy().astype(np.float64)
    return dict(zip(roots, rows, strict=True))


def _score_rows(ctx):
    snapshots = _snapshots.get()
    if snapshots is None or getattr(ctx, "scripted", False):
        return {}
    ctx = vars(ctx).get("_pose_source", ctx)
    key = id(ctx.scene)
    if key not in snapshots:
        snapshots[key] = _snapshot(ctx.scene)
    return snapshots[key]


def _index(ctx):
    return int(getattr(ctx, "env_id", 0))


def _score_index(ctx):
    return _index(vars(ctx).get("_pose_source", ctx))


def _world_pose(ctx, name: str) -> torch.Tensor:
    poses = ctx.scene[name].data.root_link_pose_w.torch
    return poses[_index(ctx)]


def _task_positions(ctx, point: torch.Tensor) -> torch.Tensor:
    origins = getattr(ctx.scene, "env_origins", None)
    # Scripted controllers combine these points with world-space servo poses.
    # Policy predicates compare them to local episode targets from reset.
    if origins is not None and not getattr(ctx, "scripted", False):
        point = point - origins[_index(ctx)]
    return point


def task_poses(ctx, names: tuple[str, ...]) -> np.ndarray:
    rows = _score_rows(ctx)
    if all(name in rows for name in names):
        return np.stack([rows[name][_score_index(ctx)] for name in names])
    poses = torch.stack([_world_pose(ctx, name) for name in names]).detach()
    poses[:, :3] = _task_positions(ctx, poses[:, :3])
    return poses.cpu().numpy().astype(np.float64)


def obj_pos(ctx, name: str) -> np.ndarray:
    rows = _score_rows(ctx)
    if name in rows:
        return rows[name][_score_index(ctx), :3].copy()
    point = _task_positions(ctx, _world_pose(ctx, name)[:3])
    return point.detach().cpu().numpy().astype(np.float64)


def obj_quat_xyzw(ctx, name: str) -> np.ndarray:
    rows = _score_rows(ctx)
    if name in rows:
        return rows[name][_score_index(ctx), 3:7].copy()
    quat = _world_pose(ctx, name)[3:7]
    return quat.detach().cpu().numpy().astype(np.float64)
