"""Convert a pad's world frame to the public position-quaternion pose."""

from __future__ import annotations

import numpy as np


def matrix_pose(matrix: np.ndarray) -> np.ndarray:
    """Returns `[xyz, qx, qy, qz, qw]` float32 from a `(4, 4)` frame."""
    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    quaternion = _quaternion(rotation)
    return np.concatenate(
        [np.asarray(matrix)[:3, 3], quaternion]
    ).astype(np.float32)


def _quaternion(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        return _positive_trace(rotation, trace)
    return _nonpositive_trace(rotation)


def _nonpositive_trace(rotation: np.ndarray) -> np.ndarray:
    if _x_largest(rotation):
        return _x_trace(rotation)
    if rotation[1, 1] > rotation[2, 2]:
        return _y_trace(rotation)
    return _z_trace(rotation)


def _positive_trace(
    rotation: np.ndarray,
    trace: float,
) -> np.ndarray:
    scale = 2.0 * np.sqrt(trace + 1.0)
    return np.array([
        (rotation[2, 1] - rotation[1, 2]) / scale,
        (rotation[0, 2] - rotation[2, 0]) / scale,
        (rotation[1, 0] - rotation[0, 1]) / scale,
        0.25 * scale,
    ])


def _x_largest(rotation: np.ndarray) -> bool:
    return (
        rotation[0, 0] > rotation[1, 1]
        and rotation[0, 0] > rotation[2, 2]
    )


def _x_trace(rotation: np.ndarray) -> np.ndarray:
    scale = 2.0 * np.sqrt(
        1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]
    )
    return np.array([
        0.25 * scale,
        (rotation[0, 1] + rotation[1, 0]) / scale,
        (rotation[0, 2] + rotation[2, 0]) / scale,
        (rotation[2, 1] - rotation[1, 2]) / scale,
    ])


def _y_trace(rotation: np.ndarray) -> np.ndarray:
    scale = 2.0 * np.sqrt(
        1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]
    )
    return np.array([
        (rotation[0, 2] - rotation[2, 0]) / scale,
        0.25 * scale,
        (rotation[1, 2] + rotation[2, 1]) / scale,
        (rotation[1, 0] - rotation[0, 1]) / scale,
    ])


def _z_trace(rotation: np.ndarray) -> np.ndarray:
    scale = 2.0 * np.sqrt(
        1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]
    )
    return np.array([
        (rotation[1, 0] - rotation[0, 1]) / scale,
        (rotation[0, 2] - rotation[2, 0]) / scale,
        0.25 * scale,
        (rotation[0, 1] + rotation[1, 0]) / scale,
    ])
