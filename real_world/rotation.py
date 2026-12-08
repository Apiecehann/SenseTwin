"""Pure-NumPy SE(3)/SO(3) helpers and rotated camera geometry for real-world deployment.

Kept free of `sensetwin.learning.export` (`StrEnum` Python 3.11+ imports) so hardware preflight
(`--doctor`) and calibration utilities also run on Python 3.10 robot-station environments while
using the exact same `atan2` + near-pi `(R + I)/2` column logarithm as the dataset exporter.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def _quat_to_matrix_f64(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    row0 = np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)], axis=-1)
    row1 = np.stack([2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)], axis=-1)
    row2 = np.stack([2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def _rotation_vector_near_pi_f64(rotation: np.ndarray) -> np.ndarray:
    sym = 0.5 * (rotation + np.eye(3, dtype=np.float64))
    diagonal = np.clip(np.diagonal(sym, axis1=-2, axis2=-1), 0.0, None)
    axis_index = int(np.argmax(diagonal))
    picked = sym[:, axis_index]
    norm = float(np.linalg.norm(picked))
    if norm <= _EPS:
        return np.array([np.pi, 0.0, 0.0], dtype=np.float64)
    return (picked / norm) * np.pi


def _rotation_vector_f64(rotation: np.ndarray) -> np.ndarray:
    rot = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rot))
    skew = np.array(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]],
        dtype=np.float64,
    )
    sine = 0.5 * float(np.linalg.norm(skew))
    cosine = float(np.clip(0.5 * (trace - 1.0), -1.0, 1.0))
    if sine < 1e-6 and cosine < 0.0:
        return _rotation_vector_near_pi_f64(rot)
    angle = float(np.arctan2(sine, cosine))
    scale = (angle / (2.0 * sine)) if sine > _EPS else 0.5
    return skew * scale


def _rotvec_to_quat_f64(vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-6:
        sin_scale = 0.5 - (angle * angle) / 48.0
        cos_scale = 0.125 - (angle * angle) / 3840.0
    else:
        half = 0.5 * angle
        sin_scale = float(np.sin(half)) / angle
        cos_scale = (1.0 - float(np.cos(half))) / (angle * angle)
    xyz = vec * sin_scale
    w = 1.0 - (angle * angle) * cos_scale
    return np.array([xyz[0], xyz[1], xyz[2], w], dtype=np.float64)


def matrix_to_quat_xyzw(rotation: np.ndarray) -> np.ndarray:
    """Convert a `(3, 3)` rotation matrix to a unit `(x, y, z, w)` scalar-last quaternion."""
    rv = _rotation_vector_f64(rotation)
    quat = _rotvec_to_quat_f64(rv)
    norm = float(np.linalg.norm(quat))
    if norm <= _EPS:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return (quat / norm).astype(np.float32)


def quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert a scalar-last `(x, y, z, w)` quaternion to a `(3, 3)` rotation matrix."""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm <= _EPS:
        return np.eye(3, dtype=np.float32)
    return _quat_to_matrix_f64(q / norm).astype(np.float32)


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map from a 3D rotation vector `[rx, ry, rz]` (rad) to `SO(3)`."""
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    return _quat_to_matrix_f64(_rotvec_to_quat_f64(rv)).astype(np.float32)


def matrix_to_rotvec(rotation: np.ndarray) -> np.ndarray:
    """Exact logarithmic map on `SO(3)` including near-identity series and `180 deg` mixed-sign axes."""
    return _rotation_vector_f64(rotation).astype(np.float32)


def encode_eef_state(ee_to_base: np.ndarray, gripper_width: float, state_dim: int = 8) -> np.ndarray:
    """Encode `(ee_to_base_4x4, gripper_width_m)` into SenseTwin's 8D (`xyzw`) or 10D (`rot6d`) EEF state."""
    pose = np.asarray(ee_to_base, dtype=np.float32).reshape(4, 4)
    pos = pose[:3, 3]
    rot = pose[:3, :3]
    grip = np.array([float(gripper_width)], dtype=np.float32)
    if state_dim == 8:
        return np.concatenate([pos, matrix_to_quat_xyzw(rot), grip]).astype(np.float32)
    if state_dim == 10:
        rot6d = np.concatenate([rot[:, 0], rot[:, 1]]).astype(np.float32)
        return np.concatenate([pos, rot6d, grip]).astype(np.float32)
    raise ValueError(f"Unsupported EEF state_dim={state_dim}; expected 8 or 10")


def adjust_intrinsics_rotate_180(intrinsics_k: np.ndarray, width: int, height: int) -> np.ndarray:
    """Update pinhole intrinsics `(cx, cy)` when an image is rotated 180 degrees (`np.rot90(img, 2)`)."""
    k = np.asarray(intrinsics_k, dtype=np.float32).reshape(3, 3).copy()
    k[0, 2] = float(width - 1) - float(k[0, 2])
    k[1, 2] = float(height - 1) - float(k[1, 2])
    return k


def rotate_optical_extrinsics_180(cam_to_parent: np.ndarray) -> np.ndarray:
    """Post-multiply `T_cam_to_parent` by `diag(-1, -1, 1, 1)` for a 180-degree rotated pixel grid.

    When `hand_eye` was calibrated on unrotated sensor pixels `(u, v)` and runtime images are rotated
    by 180 degrees `(u', v') = (W - 1 - u, H - 1 - v)` with positive `(fx, fy)`, the rotated camera
    frame's `+X` and `+Y` axes point opposite to the unrotated optical axes (`R_z(pi)`). Composing both
    `adjust_intrinsics_rotate_180` and `rotate_optical_extrinsics_180` preserves exact 3D rays.
    """
    tf = np.asarray(cam_to_parent, dtype=np.float64).reshape(4, 4).copy()
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return (tf @ flip).astype(np.float32)
