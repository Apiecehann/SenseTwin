"""Native retarded distances for moving posed sources."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from ..core.constants import C_AIR
from .radiation_budget import Budget, fp64_bytes
from .radiation_moving_distance_plan import PreparedMovingDistance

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
    from ..core.numeric import numeric

    local = receiver
    if not receiver.size:
        return receiver
    for rotation, translation in transforms:
        pose = np.concatenate((np.ravel(translation), np.ravel(rotation)))
        local = numeric(705, pose, local, local.size).reshape(local.shape)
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


def _current_distance(points, receivers, minimum_distance=0.0):
    from ..core.numeric import numeric

    shape = len(points), len(receivers)
    count = shape[0] * shape[1]
    if not count:
        return np.empty(shape)
    packed = np.concatenate((points.ravel(), receivers.ravel()))
    distance = numeric(703, [len(points), minimum_distance], packed, count)
    return distance.reshape(shape) if distance[0] else None


def _subsonic_bound(points, geometry):
    from ..core.numeric import numeric

    params = [*geometry.motion_speeds, C_AIR]
    return bool(numeric(704, params, points, 1)[0])


def _valid_ratio(ratio):
    return bool(np.all(np.isfinite(ratio)) and np.all(ratio >= 0.0))


def _plan_budget(receiver, times, track):
    host = fp64_bytes(receiver.shape, times.shape, track.shape)
    host += fp64_bytes(receiver.shape, times.shape, times.shape)
    _checked_budget(Budget(host=host), "native")
    return host


def _checked_budget(estimate, backend):
    try:
        return estimate.checked()
    except RuntimeError as error:
        raise RuntimeError(
            f"moving radiation geometry backend={backend} device=cpu "
            f"budget=device_bytes={estimate.device},"
            f"host_bytes={estimate.host}; "
            f"reason={error!r}") from error


def _block_budget(points, times):
    shape = (len(points), len(times))
    host = fp64_bytes(points.shape, shape, shape)
    return host + 4 * shape[0] * shape[1]


def _bracket_arrays(base, count):
    ratio, travel = base.bracket_bound
    ratios = np.full(count, ratio)
    travel = np.full(count, travel)
    return (ratios, travel) if _valid_ratio(ratios) else None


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
    _checked_budget(Budget(host=host), "native")
    current = _current_distance(
        points, base.local_receiver(receiver), minimum_distance)
    if current is None:
        return None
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


def dispatch_moving_distance(points, receivers, times, receiver_at,
                             sample_rate, track_geometry, *,
                             minimum_distance=0.0, backend="auto"):
    """Use native retarded geometry; CPU reference requires explicit opt-in."""
    if backend not in ("auto", "native", "numpy"):
        raise ValueError("backend must be 'auto', 'native' or 'numpy'")
    distance = moving_distance(
        points, receivers, times, receiver_at, sample_rate, track_geometry,
        minimum_distance=minimum_distance)
    if distance is not None:
        return distance
    args = points, receivers, times, receiver_at, sample_rate, track_geometry
    return _unavailable(args, backend, minimum_distance)


def _unavailable(args, backend, minimum_distance):
    local = _local_inputs(*args)
    if backend != "numpy":
        _reject_unavailable(local)
    return _reference(local, args, minimum_distance)


def _reject_unavailable(local):
    if local is not None and not _subsonic_bound(local[0], local[4]):
        from .retarded_time import RetardedTimeError

        raise RetardedTimeError(
            "retarded geometry needs subsonic source motion")
    reason = ("native executor is not bound" if _native_batch.get() is None
              else "native geometry is unsupported or invalid")
    raise RuntimeError(
        f"moving radiation geometry backend=native device=cpu "
        f"unavailable; reason={reason}")


def _reference(local, args, minimum_distance):
    from .posed_geometry import _TrackGeometry
    from .radiation_geometry_warp import cpu_tracked_distance

    points, receivers, times, receiver_at, sample_rate, track_geometry = args
    if local is None:
        return cpu_tracked_distance(
            points, receivers, times, receiver_at, sample_rate, track_geometry,
            minimum_distance=minimum_distance)
    points, receiver, times, _track, base = local
    reference = _TrackGeometry(base.pose, times, receiver, sample_rate)
    return cpu_tracked_distance(
        points, receiver, times, lambda _values: receiver,
        sample_rate, reference, minimum_distance=minimum_distance)
