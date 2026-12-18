"""Capture and fuse the declared RGB-D views in environment space."""

from __future__ import annotations

from typing import Any

import numpy as np

from sensetwin.sensors.vision.camera import camera_entity_name
from sensetwin.sensors.vision.camera_sample import sample_camera
from sensetwin.sensors.geometry.geometry_3d import (
    DEFAULT_WORKSPACE_BOUNDS, CameraViewSample, FusedPointCloud, VoxelGrid3D,
    fuse_multiview_pointcloud, voxelize_pointcloud,
)


def simulation_time(env) -> float:
    return float(env.sim.get_physics_step_count()) * float(env.cfg.sim.dt)


def policy_depth_views(env) -> tuple[str, ...]:
    """Return cameras selected for policy geometry."""
    return tuple(env.cfg.sensors.observe)


def capture_multiview_3d(
    env,
    *,
    env_index: int = 0,
    views: tuple[str, ...] | None = None,
    sensed: dict[str, dict] | None = None,
    bounds: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = DEFAULT_WORKSPACE_BOUNDS,
    voxel_leaf_m: float = 0.0035,
    voxel_size_m: float = 0.010,
    num_points: int | None = None,
    use_fps: bool = False,
    compute_voxels: bool = True,
    allow_record_views: bool = False,
    backend: str = "cuda",
    fuse: bool = True,
) -> tuple[
    list[CameraViewSample], FusedPointCloud | None, VoxelGrid3D | None
]:
    """Capture calibrated RGB-D views and fuse world XYZRGB and voxels.

    By default only observed cameras are fused. Record cameras require
    `allow_record_views=True`. Pass `sensed` to reuse sampled RGB, depth and
    pose without extra renders. `fuse=False` defers fusion to the caller.
    """
    mounts = {mount.name: mount for mount in env.cfg.sensors.resolved_mounts()}
    chosen = _capture_view_names(env, views, allow_record_views)
    origin = _capture_env_origin(env, int(env_index))
    cam_views = _capture_camera_views(
        env, chosen, mounts, sensed, int(env_index), origin,
    )
    if not fuse:
        return cam_views, None, None
    pc = fuse_multiview_pointcloud(
        cam_views, bounds=bounds, voxel_leaf_m=voxel_leaf_m,
        num_points=num_points, use_fps=use_fps, backend=backend,
    )
    vg = None
    if compute_voxels:
        vg = voxelize_pointcloud(pc, voxel_size_m=voxel_size_m, bounds=bounds)
    return cam_views, pc, vg


def _capture_view_names(
    env, views, allow_record_views: bool,
) -> tuple[str, ...]:
    observed = set(policy_depth_views(env))
    chosen = _choose_capture_views(env, views)
    if allow_record_views:
        return chosen
    _reject_record_views(chosen, observed)
    return chosen


def _choose_capture_views(env, views) -> tuple[str, ...]:
    if views is not None:
        return tuple(views)
    return policy_depth_views(env)


def _reject_record_views(chosen: tuple[str, ...], observed: set) -> None:
    non_observed = [view for view in chosen if view not in observed]
    if non_observed:
        raise ValueError(
            f"camera view(s) {non_observed} are visualization-only "
            f"(not in role='observe': {sorted(observed)}) and cannot be "
            "fused into policy 3D geometry; pass allow_record_views=True "
            "for offline visualization only"
        )


def _capture_env_origin(env, env_index: int) -> np.ndarray:
    try:
        origins = env.scene.env_origins
        raw = origins[env_index]
        value = _origin_array(raw)
        origin = np.asarray(value, dtype=np.float32)
    except Exception as exc:
        raise RuntimeError(
            f"failed to read scene.env_origins[{env_index}] for 3D capture"
        ) from exc
    if not _valid_origin(origin):
        raise RuntimeError(
            f"scene.env_origins[{env_index}] must be a finite XYZ triple"
        )
    return origin


def _origin_array(raw: Any) -> np.ndarray:
    if hasattr(raw, "detach"):
        return raw.detach().cpu().numpy()
    return np.asarray(raw)


def _valid_origin(origin: np.ndarray) -> bool:
    return origin.shape == (3,) and bool(np.isfinite(origin).all())


def _capture_camera_views(
    env, chosen: tuple[str, ...], mounts: dict, sensed: dict | None,
    env_index: int, env_origin: np.ndarray,
) -> list[CameraViewSample]:
    now = simulation_time(env)
    cam_views: list[CameraViewSample] = []
    for name in chosen:
        mount = mounts[name]
        rgb_arr, depth_arr, pose_arr = _capture_view_arrays(
            env, name, mount, sensed, env_index, now,
        )
        pose_local = np.asarray(pose_arr, dtype=np.float32).copy()
        pose_local[:3] -= env_origin
        cam_views.append(CameraViewSample(
            name=name, rgb=rgb_arr, depth=depth_arr, pose_w=pose_local,
            lens=mount.lens,
            max_range=(
                float(mount.lens.far)
                if getattr(mount.lens, "far", None) else 3.0
            ),
        ))
    return cam_views


def _capture_view_arrays(
    env, name: str, mount: Any, sensed: dict | None,
    env_index: int, now: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    available = sensed is not None and f"depth:{name}" in sensed
    if available and f"camera:{name}" in sensed:
        rgb = sensed[f"camera:{name}"]["values"][env_index]
        pair = sensed[f"depth:{name}"]["values"][env_index]
        pose = sensed[f"depth:{name}"]["pose"][env_index]
    else:
        sample = sample_camera(
            env.scene[camera_entity_name(name)], mount.lens, now,
            step_id=int(env.sim.get_physics_step_count()),
            depth_profile=str(
                getattr(env.cfg.sensors, "depth_profile", "clean") or "clean"
            ),
            view_name=name,
        )
        rgb = sample.values("rgb")[env_index]
        pair = sample.values("depth")[env_index]
        pose = sample.pose[env_index]
    depth = np.where(pair[..., 1] > 0.5, pair[..., 0], 0.0).astype(np.float32)
    return rgb, depth, pose
