"""Native retarded distances for moving posed sources."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from ..core.constants import C_AIR

_native_batch: ContextVar[object | None] = ContextVar(
    "pbr_moving_native_batch", default=None)


@contextmanager
def native_batch_scope(batch):
    """Bind the renderer's native executor for this synchronous render."""
    token = _native_batch.set(batch)
    try:
        yield
    finally:
        _native_batch.reset(token)


def _positions(values, name):
    out = np.asarray(values, dtype=np.float64)
    if out.ndim < 2 or out.shape[-1] != 3:
        raise ValueError(f"{name} must end in three coordinates")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite")
    return out


def _sampled(receiver_at, times):
    receiver = _positions(receiver_at(times), "receiver_at positions")
    if receiver.shape != times.shape + (3,):
        raise ValueError(
            "receiver_at must return one position per output time")
    return np.ascontiguousarray(receiver)


def _times(values):
    out = np.asarray(values, dtype=np.float64)
    if out.ndim != 1 or not np.all(np.isfinite(out)):
        raise ValueError("times must be a finite one-dimensional array")
    return out


def _sampling(sample_rate, receiver_at):
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample_rate must be finite and positive")
    if not callable(receiver_at):
        raise ValueError("receiver_at must be callable")


def _base_view(track_geometry):
    """Unwrap static posed views into the base component local frame."""
    from .aperture_pose import _PosedTrackGeometry
    from .posed_geometry import _TrackGeometry

    transforms = []
    base = track_geometry
    while isinstance(base, _PosedTrackGeometry):
        transforms.append((base.aperture.rotation,
                           base.aperture.translation))
        base = base.geometry
    return (base, transforms) if isinstance(base, _TrackGeometry) else None


def _local_receiver(receiver, transforms):
    local = receiver
    for rotation, translation in transforms:
        local = (local - translation) @ rotation
    return local


def _local_inputs(points, receivers, times, receiver_at, sample_rate,
                  track_geometry):
    """Return base-local native inputs for one moving geometry call."""
    view = _base_view(track_geometry)
    if view is None:
        return None
    base, transforms = view
    points = _positions(points, "points")
    receivers = _positions(receivers, "receivers")
    times = _times(times)
    if receivers.shape != (len(times), 3):
        raise ValueError("receivers need one position per output time")
    _sampling(sample_rate, receiver_at)
    receiver = _local_receiver(_sampled(receiver_at, times), transforms)
    return points, receiver, times, base.pose, base


def _ratio(current, sample_rate, hold=None):
    if current.shape[1] < 2:
        return np.zeros(current.shape[1])
    from .retarded_time import _maximum_speed

    maximum = _maximum_speed(current, sample_rate, hold)
    return np.full(current.shape[1], maximum / C_AIR)


def _current_distance(current, receivers):
    offset = current - receivers[None, :, :]
    squared = np.sum(offset * offset, axis=-1)
    if np.any(squared <= 0.0) or not np.all(np.isfinite(squared)):
        return None
    return np.sqrt(squared)


def _valid_ratio(ratio):
    return bool(np.all(np.isfinite(ratio)) and np.all(ratio >= 0.0))


def moving_distance(points, receivers, times, receiver_at, sample_rate,
                    track_geometry, *, minimum_distance=0.0):
    """Return native distances, or None when the native job is unavailable."""
    batch = _native_batch.get()
    if batch is None:
        return None
    local = _local_inputs(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
    if local is None:
        return None
    points, receiver, times, track, base = local
    current = _positions(base.current(points, times), "current source")
    from .retarded_time import _bracket_bound

    ratio, travel = _bracket_bound(current, sample_rate)
    ratio = np.full(len(times), ratio)
    travel = np.full(len(times), travel)
    if not _valid_ratio(ratio):
        return None
    distance = _current_distance(current, receiver)
    if distance is None:
        return None
    current = np.maximum(distance, minimum_distance)
    return batch.moving_distance(
        track, points, receiver, times, current, ratio, travel,
        sample_rate=sample_rate, minimum_distance=minimum_distance)


def dispatch_moving_distance(points, receivers, times, receiver_at, sample_rate,
                             track_geometry, *, minimum_distance=0.0):
    """Use native retarded geometry, with the CPU solver for invalid input."""
    distance = moving_distance(
        points, receivers, times, receiver_at, sample_rate, track_geometry,
        minimum_distance=minimum_distance)
    if distance is not None:
        return distance
    from .posed_geometry import _TrackGeometry
    from .radiation_geometry_warp import cpu_tracked_distance

    local = _local_inputs(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
    if local is None:
        return cpu_tracked_distance(
            points, receivers, times, receiver_at, sample_rate, track_geometry)
    points, receiver, times, _track, base = local
    reference = _TrackGeometry(base.pose, times, receiver, sample_rate)
    return cpu_tracked_distance(
        points, receiver, times, lambda _values: receiver,
        sample_rate, reference)
