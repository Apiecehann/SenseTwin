"""Validate and sample component pose tracks at retarded times."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

_QUATERNION_TOLERANCE = 1.0e-9


def constant_pose(pose) -> bool:
    """Whether every sample has exactly the same rigid component pose."""
    return len(pose) > 0 and bool(np.all(pose == pose[0]))


@lru_cache(maxsize=32)
def _sample_axes(count):
    """Shared read-only integer sample coordinates for one track length."""
    axes = np.arange(count)
    axes.setflags(write=False)
    return axes


def pose_at(track, times, sample_rate):
    """Interpolate position and orientation with endpoint clamping."""
    if not len(track):
        raise ValueError("pose tracks need at least one sample")
    samples = np.asarray(times, dtype=float) * sample_rate
    samples = np.clip(samples, 0, len(track) - 1)
    shape = samples.shape
    samples = samples.reshape(-1)
    fixed = _fixed_pose_at(track, shape)
    if fixed is not None:
        return fixed
    indices = _sample_indices(len(track), samples)
    return _piecewise_pose_at(track, samples, indices, shape)


def _piecewise_pose_at(track, samples, indices, shape):
    starts, ends = track[indices], track[indices + 1]
    constant = np.all(starts == ends, axis=-1)
    position = starts[:, :3].copy()
    quaternion = starts[:, 3:].copy()
    if np.all(constant):
        return position.reshape(shape + (3,)), quaternion.reshape(shape + (4,))
    varying = ~constant
    varying_samples = samples[varying]
    axes = _sample_axes(len(track))
    position[varying] = np.stack([
        np.interp(varying_samples, axes, track[:, axis])
        for axis in range(3)
    ], axis=-1)
    quaternion[varying] = _slerp_aligned(
        track[:, 3:], varying_samples, indices[varying])
    return position.reshape(shape + (3,)), quaternion.reshape(shape + (4,))


def _fixed_pose_at(track, shape):
    if len(track) == 1 or (
            np.all(track[-1] == track[0]) and constant_pose(track)):
        position = np.broadcast_to(track[0, :3], shape + (3,)).copy()
        quaternion = np.broadcast_to(track[0, 3:], shape + (4,)).copy()
        return position, quaternion
    return None


def slerp(quaternions, samples):
    """Shortest-arc unit-quaternion interpolation with endpoint clamping."""
    samples = np.asarray(samples)
    if len(quaternions) == 1 or (
            np.all(quaternions[-1] == quaternions[0])
            and np.all(quaternions == quaternions[0])):
        return np.broadcast_to(
            quaternions[0], samples.shape + (4,)).copy()
    samples = np.clip(samples, 0, len(quaternions) - 1)
    return _slerp_aligned(
        quaternions, samples, _sample_indices(len(quaternions), samples))


def _sample_indices(count, samples):
    return np.clip(
        np.searchsorted(_sample_axes(count), samples, side="right") - 1,
        0, count - 2)


def _slerp_aligned(quaternions, samples, indices):
    starts, ends = quaternions[indices], quaternions[indices + 1]
    constant = _constant_quaternion_mask(
        quaternions, samples, indices, starts, ends)
    if not np.any(constant):
        return _slerp_general(starts, ends, samples, indices)
    if np.all(constant):
        return starts.copy()
    result = starts.copy()
    varying = ~constant
    result[varying] = _slerp_general(
        starts[varying], ends[varying], samples[varying], indices[varying])
    return result


def _constant_quaternion_mask(quaternions, samples, indices, starts, ends):
    # Exact equal or sign-equivalent adjacent rows are constant segments.
    if samples.size < len(quaternions):
        return _same_rotation(starts, ends)
    segments = _same_rotation(quaternions[1:], quaternions[:-1])
    return segments[indices]


def _same_rotation(starts, ends):
    same = np.all(starts == ends, axis=-1)
    flipped = np.all(starts == -ends, axis=-1)
    return same | flipped


def _slerp_general(starts, ends, samples, indices):
    dots = np.sum(starts * ends, axis=-1, keepdims=True)
    signs = np.where(dots < 0.0, -1.0, 1.0)
    fraction = (samples - indices)[..., None]
    result = _slerp_varying(starts, ends * signs, dots * signs, fraction)
    return np.where(fraction <= 0.0, starts,
                    np.where(fraction >= 1.0, ends, result))


def _slerp_varying(starts, ends, dots, fraction):
    dots = np.clip(dots, -1.0, 1.0)
    omega = np.arccos(dots)
    sine = np.sin(omega)
    linear = np.abs(sine) < 1.0e-12
    safe = np.where(linear, 1.0, sine)
    result = (np.sin((1.0 - fraction) * omega) * starts
              + np.sin(fraction * omega) * ends) / safe
    if np.any(linear):
        result = np.where(
            linear, (1.0 - fraction) * starts + fraction * ends, result)
    return result / np.linalg.norm(result, axis=-1, keepdims=True)


def pose_tracks(poses, count):
    """Normalize one shared track or one track per assembled component."""
    values = pose_array(poses)
    if values is None:
        return component_pose_tracks(poses, count)
    return shaped_pose_tracks(values, poses, count)


def pose_array(poses):
    try:
        return np.asarray(poses, dtype=float)
    except (TypeError, ValueError):
        return None


def shaped_pose_tracks(values, poses, count):
    if values.ndim == 2:
        track = pose_track(values)
        return (track,) * count
    if values.ndim == 3:
        return component_pose_tracks(poses, count)
    raise ValueError("component poses must have shape (n_samples, 7)")


def component_pose_tracks(poses, count):
    rows = tuple(poses)
    if len(rows) != count:
        raise ValueError("pose tracks must align with base.apertures")
    tracks = tuple(pose_track(row) for row in rows)
    if len({len(track) for track in tracks}) > 1:
        raise ValueError("component poses must have equal sample counts")
    return tracks


def pose_track(values):
    out = np.array(values, dtype=float, copy=True)
    if out.ndim != 2 or out.shape[1] != 7:
        raise ValueError("component poses must have shape (n_samples, 7)")
    if not np.all(np.isfinite(out)):
        raise ValueError("component poses must be finite")
    normalize_quaternions(out)
    out.setflags(write=False)
    return out


def normalize_quaternions(poses):
    quaternions = poses[:, 3:]
    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(np.abs(norms - 1.0) > _QUATERNION_TOLERANCE):
        raise ValueError("component quaternions must have unit norm")
    quaternions /= norms[:, None]
