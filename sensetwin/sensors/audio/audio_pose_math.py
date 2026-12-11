"""Numeric validation and ``xyzw`` transform math for microphone poses."""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "AudioPoseError",
    "as_numpy",
    "compose_audio_poses",
    "finite_vector",
    "validate_pose_array",
    "validate_world_poses",
]


class AudioPoseError(ValueError):
    """A microphone placement or runtime pose is invalid."""


def as_numpy(value: Any) -> np.ndarray:
    """Convert tensor, proxy, Warp and array values to host NumPy."""
    if hasattr(value, "torch"):
        return value.torch.detach().cpu().numpy()
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def finite_vector(value: Any, size: int, label: str) -> np.ndarray:
    """Return a finite one-dimensional vector of the requested size."""
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise AudioPoseError(
            f"A {label} needs {size} finite numbers"
        ) from error
    if result.shape != (size,) or not np.isfinite(result).all():
        raise AudioPoseError(f"A {label} needs {size} finite numbers")
    return result


def validate_pose_array(value: Any) -> np.ndarray:
    """Return a normalized float64 copy of an ``(E, 7)`` pose array."""
    try:
        pose = np.array(as_numpy(value), dtype=np.float64, copy=True)
    except (TypeError, ValueError) as error:
        raise AudioPoseError(
            "A runtime pose must contain finite numbers"
        ) from error
    if pose.ndim != 2 or pose.shape[1] != 7:
        raise AudioPoseError("A runtime pose must have shape (E, 7)")
    if not np.isfinite(pose).all():
        raise AudioPoseError("A runtime pose must contain finite numbers")
    norms = np.linalg.norm(pose[:, 3:7], axis=-1)
    if np.any(np.abs(norms - 1.0) > 1.0e-4):
        raise AudioPoseError("A runtime pose quaternion must have unit norm")
    pose[:, 3:7] /= norms[:, None]
    return pose


def validate_world_poses(value: Any, num_envs: int) -> np.ndarray:
    """Return a copied float32 ``(E, 7)`` world-pose array."""
    pose = validate_pose_array(value)
    if len(pose) != int(num_envs):
        raise AudioPoseError("A microphone world pose must match num_envs")
    return pose.astype(np.float32)


def compose_audio_poses(
    parent: np.ndarray, local: np.ndarray
) -> np.ndarray:
    """Compose matching ``(E, 7)`` poses as ``parent * local``."""
    parent = validate_pose_array(parent)
    local = validate_pose_array(local)
    if parent.shape != local.shape:
        raise AudioPoseError("Parent and local poses must have the same shape")
    rotation = _quat_matrix(parent[:, 3:7])
    position = (
        parent[:, :3]
        + np.einsum("eij,ej->ei", rotation, local[:, :3])
    )
    quaternion = _quat_mul(parent[:, 3:7], local[:, 3:7])
    return np.concatenate((position, quaternion), axis=-1).astype(np.float32)


def _quat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = np.moveaxis(left, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        axis=-1,
    )


def _quat_matrix(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = np.moveaxis(quaternion, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(quaternion.shape[:-1] + (3, 3))
