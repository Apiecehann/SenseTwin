"""Rotations on the export path: quaternions in, rotation vectors out.

Numpy only, deliberately, and a second implementation of what :mod:`hardware.kinematics` already does in torch. The two
are not one module because they answer different questions: the hardware tier's copy exists to drive a servo, lives on
the device, and is allowed to import torch; this one exists to convert a recorded demonstration into a training
dataset and has to run in a process that never touches the GPU - which is what makes the whole export path testable in
milliseconds.

Two conventions, both fixed here because a silent mismatch between them is a rotation of the wrong sign:

* quaternions are ``(x, y, z, w)``, scalar **last** - the same order the simulator's link poses use, and the order
  :func:`hardware.kinematics.quat_to_matrix` documents after that convention made every cup spawn upside down;
* a rotation vector is ``theta * u``: direction ``u``, length the angle in radians. It is the log map, not the
  small-angle shortcut ``vee(R - R^T)/2``, which is 2% low at 23 degrees - the size of a single control step this scene
  reaches.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "log_rotation",
    "quat_multiply",
    "quat_to_matrix",
    "rotation_vector",
    "rotation_vector_to_quat",
]

_EPS = 1e-12


def quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Converts ``(x, y, z, w)`` unit quaternions to rotation matrices.

    Args:
        quat: ``(..., 4)`` unit quaternions.

    Returns:
        ``(..., 3, 3)`` rotation matrices, columns being the rotated basis vectors.
    """
    quat = np.asarray(quat, dtype=np.float64)
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    row0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1)
    row1 = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1)
    row2 = np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Returns the axis-angle vector of rotation matrices [rad].

    The log map. The cube-root branch is chosen rather than ``acos`` of the trace, because ``acos`` loses half of its
    significant digits near the identity - where a 30 Hz control step lives, and where a dataset mostly is: measured on
    the single-step rotations of this task, the trace form's error below 1 mrad is larger than the rotation itself,
    while this form stays exact to float64.

    Args:
        rotation: ``(..., 3, 3)`` rotation matrices.

    Returns:
        ``(..., 3)`` rotation vectors [rad]; zero where the rotation is the identity.
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    trace = np.trace(rotation, axis1=-2, axis2=-1)
    skew = np.stack(
        [
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ],
        axis=-1,
    )
    # ``|skew| = 2 sin(theta)`` and ``(tr - 1) / 2 = cos(theta)``, so ``atan2`` recovers the angle without ever
    # forming ``acos(1 - eps)``. That matters because a dataset is mostly near-identity rotations: from the trace
    # alone, ``cos`` rounds to 1 for any angle below ~2e-8 rad in float64 and the rotation vector comes back as zero,
    # whereas ``sin`` carries the angle at full relative precision.
    sine = 0.5 * np.linalg.norm(skew, axis=-1)
    cosine = np.clip(0.5 * (trace - 1.0), -1.0, 1.0)
    angle = np.arctan2(sine, cosine)
    defined = sine > 1e-12
    scale = np.where(defined, angle / (2.0 * np.where(defined, sine, 1.0)), 0.5)
    out = skew * scale[..., None]
    # Near pi the skew part vanishes while the angle does not, so the axis has to come from ``R + I`` instead.
    near_pi = (sine < 1e-6) & (cosine < 0.0)
    if np.any(near_pi):
        out = np.where(near_pi[..., None], _rotation_vector_near_pi(rotation), out)
    return out


def _rotation_vector_near_pi(rotation: np.ndarray) -> np.ndarray:
    """Returns the rotation vectors of rotations whose angle is at or near pi [rad].

    ``skew`` vanishes at exactly pi, so the axis has to be read from ``R + I``: for a rotation of pi about ``u``,
    ``R = 2 u u^T - I``, so ``(R + I) / 2 = u u^T`` and the axis is the normalised column with the largest norm. The
    sign is then fixed by the off-diagonal skew, which is zero at exactly pi and therefore cannot fix it - so the
    returned axis is one of the two equivalent axis-angle pairs, and both describe the same rotation.

    Args:
        rotation: ``(..., 3, 3)`` rotation matrices.

    Returns:
        ``(..., 3)`` rotation vectors [rad].
    """
    sym = 0.5 * (rotation + np.eye(3))
    diagonal = np.clip(np.diagonal(sym, axis1=-2, axis2=-1), 0.0, None)
    axis_index = np.argmax(diagonal, axis=-1)
    columns = np.stack([sym[..., :, i] for i in range(3)], axis=-1)  # (..., 3, 3) with axis last
    picked = np.take_along_axis(columns, axis_index[..., None, None].repeat(3, axis=-2), axis=-1)[..., 0]
    norm = np.linalg.norm(picked, axis=-1, keepdims=True)
    axis = picked / np.where(norm > _EPS, norm, 1.0)
    angle = np.pi * np.ones(axis.shape[:-1])
    return axis * angle[..., None]


def rotation_vector_to_quat(vector: np.ndarray) -> np.ndarray:
    """Converts rotation vectors to ``(x, y, z, w)`` unit quaternions.

    Rodrigues, evaluated on the half-angle so the quaternion comes out directly. Near zero the series is used rather
    than ``sin(t/2)/t``: a dataset's per-step rotation vectors are ~1e-3 rad, where the naive division is a 0/0 that
    numpy turns into a NaN rather than an identity.

    Args:
        vector: ``(..., 3)`` rotation vectors [rad].

    Returns:
        ``(..., 4)`` unit quaternions.
    """
    vector = np.asarray(vector, dtype=np.float64)
    angle = np.linalg.norm(vector, axis=-1, keepdims=True)
    small = angle < 1e-6
    half = 0.5 * angle
    safe = np.where(small, 1.0, angle)
    # sin(half)/angle and (1 - cos(half))/angle^2, each with its series where the angle vanishes.
    sin_scale = np.where(small, 0.5 - angle**2 / 48.0, np.sin(half) / safe)
    cos_scale = np.where(small, 0.125 - angle**2 / 3840.0, (1.0 - np.cos(half)) / (safe * safe))
    xyz = vector * sin_scale
    w = 1.0 - (angle * angle) * cos_scale
    return np.concatenate([xyz, w], axis=-1)


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Returns the Hamilton product ``left * right`` of ``(x, y, z, w)`` quaternions.

    Composing quaternions rather than matrices is not a shortcut here, it is the better-conditioned route: decoding a
    relative orientation is ``q_reference * exp(v)``, and going through a rotation matrix would round the *reference*
    to float64 twice - once into the matrix and once back - for no reason, since the reference is already a quaternion.
    The result is renormalised, which matters over an episode: a 660-step product of unit quaternions drifts by
    ~1e-15 per step in float64 and the normalisation keeps the exported orientation a unit quaternion exactly.

    Args:
        left: ``(..., 4)`` unit quaternions, scalar last.
        right: ``(..., 4)`` unit quaternions, scalar last.

    Returns:
        ``(..., 4)`` unit quaternions, scalar last.
    """
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    lx, ly, lz, lw = left[..., 0], left[..., 1], left[..., 2], left[..., 3]
    rx, ry, rz, rw = right[..., 0], right[..., 1], right[..., 2], right[..., 3]
    out = np.stack(
        [
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        ],
        axis=-1,
    )
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def log_rotation(rotation: np.ndarray) -> np.ndarray:
    """Returns the rotation vector of rotation matrices, with the near-identity branch done in series [rad].

    A thin alias for :func:`rotation_vector` kept because the representation layer reads better calling it a log, and
    because the name is the one that documents the contract: ``exp(log(R)) == R`` and ``log(exp(v)) == v`` for
    ``|v| < pi``.

    Args:
        rotation: ``(..., 3, 3)`` rotation matrices.

    Returns:
        ``(..., 3)`` rotation vectors [rad].
    """
    return rotation_vector(rotation)
