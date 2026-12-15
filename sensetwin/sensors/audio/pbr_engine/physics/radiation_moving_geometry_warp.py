"""Native retarded distances for moving posed sources."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from scipy.spatial.distance import cdist

from ..core.constants import C_AIR
from .radiation_budget import Budget, fp64_bytes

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


def _current_distance(points, receivers):
    distance = cdist(points, receivers)
    if np.any(distance <= 0.0) or not np.all(np.isfinite(distance)):
        return None
    return distance


def _subsonic_bound(points, geometry):
    translation, rotation = geometry.motion_speeds
    radius = float(np.max(np.linalg.norm(points, axis=1)))
    return (translation + rotation * radius) / C_AIR < 1.0


def _valid_ratio(ratio):
    return bool(np.all(np.isfinite(ratio)) and np.all(ratio >= 0.0))


def _plan_budget(receiver, times, track):
    host = fp64_bytes(receiver.shape, times.shape, track.shape)
    host += fp64_bytes(receiver.shape, times.shape, times.shape)
    Budget(host=host).checked()
    return host


def _block_budget(points, times):
    shape = (len(points), len(times))
    host = fp64_bytes(points.shape, shape, shape)
    return host + 4 * shape[0] * shape[1]


def _bracket_arrays(base, count):
    ratio, travel = base.bracket_bound
    ratios = np.full(count, ratio)
    travel = np.full(count, travel)
    return (ratios, travel) if _valid_ratio(ratios) else None


class PreparedMovingDistance:
    """Reuse receiver, bracket and pose work across surface node blocks."""

    def __init__(self, batch, track, receiver, current_receiver, times,
                 base, sample_rate, minimum_distance, ratios, travel,
                 plan_bytes):
        self.batch = batch
        self.track = track
        self.receiver = receiver
        self.current_receiver = current_receiver
        self.times = times
        self.base = base
        self.sample_rate = sample_rate
        self.minimum_distance = minimum_distance
        self.ratios = ratios
        self.travel = travel
        self.plan_bytes = plan_bytes

    def distance(self, points):
        request = self._request(points)
        if request is None:
            return None
        return self.batch.moving_distance(
            *request, sample_rate=self.sample_rate,
            minimum_distance=self.minimum_distance)

    def distance_many(self, points_list):
        """Render valid blocks together, preserving request order and flags."""
        requests = [self._request(points) for points in points_list]
        valid = [request for request in requests if request is not None]
        results = iter(self.batch.moving_distances(
            valid, sample_rate=self.sample_rate,
            minimum_distance=self.minimum_distance) if valid else ())
        return [next(results) if request is not None else None
                for request in requests]

    def _request(self, points):
        points = _positions(points, "points")
        host = self.plan_bytes + _block_budget(points, self.times)
        Budget(host=host).checked()
        distance = _current_distance(points, self.current_receiver)
        if distance is None:
            return None
        current = np.maximum(
            distance, self.minimum_distance, out=distance)
        request = (self.track, points, self.receiver, self.times, current,
                   self.ratios, self.travel)
        return request

    def fallback(self, points):
        from .posed_geometry import _TrackGeometry
        from .radiation_geometry_warp import cpu_tracked_distance

        reference = _TrackGeometry(
            self.base.pose, self.times, self.receiver, self.sample_rate)
        return cpu_tracked_distance(
            points, self.receiver, self.times, lambda _values: self.receiver,
            self.sample_rate, reference,
            minimum_distance=self.minimum_distance)


def _prepare_local(points, receivers, times, receiver_at, sample_rate,
                   track_geometry):
    local = _local_inputs(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
    if local is None or not len(local[0]) or not len(local[2]):
        return None
    plan_bytes = _plan_budget(local[1], local[2], local[3])
    return local, plan_bytes


def _plan_arrays(points, base, times):
    if not _subsonic_bound(points, base):
        return None
    return _bracket_arrays(base, len(times))


def _build_plan(batch, local, plan_bytes, sample_rate, minimum_distance):
    _points, receiver, times, track, base = local
    bracket = _plan_arrays(_points, base, times)
    if bracket is None:
        return None
    ratios, travel = bracket
    return PreparedMovingDistance(
        batch, track, receiver, base.local_receiver(receiver), times, base,
        sample_rate, minimum_distance, ratios, travel, plan_bytes)


def _attempt_geometry(points, receiver, base, times, plan_bytes,
                      minimum_distance):
    """Validate brackets and budget, then prepare bounded current distances."""
    bracket = _plan_arrays(points, base, times)
    if bracket is None:
        return None
    host = plan_bytes + _block_budget(points, times)
    Budget(host=host).checked()
    current = _current_distance(points, base.local_receiver(receiver))
    if current is None:
        return None
    np.maximum(current, minimum_distance, out=current)
    return bracket[0], current


def _attempt_inputs(points, receivers, times, receiver_at, sample_rate,
                    track_geometry, minimum_distance):
    """Prepare bounded native inputs without requiring a renderer batch."""
    prepared = _prepare_local(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
    if prepared is None:
        return None
    local, plan_bytes = prepared
    points, receiver, times, track, base = local
    geometry = _attempt_geometry(
        points, receiver, base, times, plan_bytes, minimum_distance)
    if geometry is None:
        return None
    ratio, current = geometry
    return (points, receiver, times, current, track), ratio


def prepare_moving_distance(points, receivers, times, receiver_at,
                            sample_rate, track_geometry, *,
                            minimum_distance=0.0):
    """Prepare shared native inputs once for one moving surface projection."""
    batch = _native_batch.get()
    if batch is None:
        return None
    prepared = _prepare_local(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
    if prepared is None:
        return None
    local, plan_bytes = prepared
    return _build_plan(
        batch, local, plan_bytes, sample_rate, minimum_distance)


def moving_distance(points, receivers, times, receiver_at, sample_rate,
                    track_geometry, *, minimum_distance=0.0):
    """Return native distances, or None when the native job is unavailable."""
    plan = prepare_moving_distance(
        points, receivers, times, receiver_at, sample_rate, track_geometry,
        minimum_distance=minimum_distance)
    return None if plan is None else plan.distance(points)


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
            points, receivers, times, receiver_at, sample_rate, track_geometry,
            minimum_distance=minimum_distance)
    points, receiver, times, _track, base = local
    reference = _TrackGeometry(base.pose, times, receiver, sample_rate)
    return cpu_tracked_distance(
        points, receiver, times, lambda _values: receiver,
        sample_rate, reference, minimum_distance=minimum_distance)
