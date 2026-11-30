"""Visible-depth geometry in metres; camera coordinates are OpenGL (docs/04-hardware §15)."""
from __future__ import annotations

import numpy as np

from sensetwin.sensors.vision.lens import LensModel
from sensetwin.sensors.vision.rays import ray_grid


def depth_to_pointcloud(
    depth: np.ndarray,
    lens: LensModel,
    *,
    depth_kind: str = "ray_distance",
    camera_to_world: np.ndarray | None = None,
    max_range: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject (..., H, W) samples into (..., H, W, 3), with a validity mask.

    The optional pose has shape (..., 7), position then xyzw. No pixel is
    resampled and no invalid sample is replaced with an apparent surface.
    """
    values = np.asarray(depth, dtype=np.float64)
    if values.ndim < 2 or values.shape[-2:] != (lens.height, lens.width):
        raise ValueError(f"depth shape {values.shape} disagrees with lens {lens.height}x{lens.width}")
    if depth_kind not in ("ray_distance", "z"):
        raise ValueError(f"unknown depth convention {depth_kind!r}")
    if max_range is not None and (not np.isfinite(max_range) or max_range <= 0):
        raise ValueError("max_range must be a positive finite distance in metres")
    grid = ray_grid(lens)
    origins = np.asarray(grid.origins, dtype=np.float64) * (1, 1, -1)
    directions = np.asarray(grid.directions, dtype=np.float64) * (1, 1, -1)
    valid = np.isfinite(values) & (values > 0) & grid.inside
    if max_range is not None:
        valid &= values <= max_range
    distance = np.where(valid, values, 0)
    if depth_kind == "z":
        forward = -directions[..., 2]
        valid &= forward > 1e-8
        distance = np.divide(distance + origins[..., 2], forward,
                             out=np.zeros_like(distance), where=forward > 1e-8)
    points = origins + distance[..., None] * directions
    if camera_to_world is not None:
        points = transform_points(points, camera_to_world)
    return np.where(valid[..., None], points, np.nan).astype(np.float32), valid


def transform_points(points: np.ndarray, camera_to_world: np.ndarray) -> np.ndarray:
    """Apply a camera-to-world xyzw pose; require a finite, unit rotation."""
    points = np.asarray(points, dtype=np.float64)
    pose = np.asarray(camera_to_world, dtype=np.float64)
    if points.ndim < 3 or points.shape[-1] != 3 or pose.shape[-1:] != (7,):
        raise ValueError("expected (..., H, W, 3) points and (..., 7) camera poses")
    if not np.isfinite(pose).all():
        raise ValueError("camera pose must be finite")
    norm = np.linalg.norm(pose[..., 3:], axis=-1, keepdims=True)
    if np.any(np.abs(norm - 1) > 1e-3):
        raise ValueError("camera quaternion must be unit length")
    rotation = pose[..., 3:] / norm
    vector = rotation[..., None, None, :3]
    scalar = rotation[..., None, None, 3:4]
    try:
        cross = 2 * np.cross(vector, points)
        return points + scalar * cross + np.cross(vector, cross) + pose[..., None, None, :3]
    except ValueError as exc:
        raise ValueError("camera pose batch does not match point-cloud batch") from exc


def pointcloud_input(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Finite metric XYZ plus an explicit fourth validity channel for a model."""
    xyz = np.asarray(points, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if xyz.shape != (*mask.shape, 3):
        raise ValueError("point coordinates and validity shapes disagree")
    if not np.isfinite(xyz[mask]).all():
        raise ValueError("a valid point contains non-finite coordinates")
    return np.concatenate((np.where(mask[..., None], xyz, 0), mask[..., None]), axis=-1).astype(np.float32)
