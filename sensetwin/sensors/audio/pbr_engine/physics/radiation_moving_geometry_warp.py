"""Optional FP64 Warp retarded distances for moving posed sources."""
from __future__ import annotations

import numpy as np

from ..core.constants import C_AIR

_MIN_GPU_ELEMENTS = 65_536


def _eligible(points, times, min_elements):
    limit = _MIN_GPU_ELEMENTS if min_elements is None else min_elements
    return len(points) * len(times) > 0 and len(points) * len(times) >= limit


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


def _essential_inputs(points, receivers, times, receiver_at, sample_rate,
                      track_geometry):
    from .posed_geometry import _TrackGeometry
    from .posed_pose_warp import _track

    if not isinstance(track_geometry, _TrackGeometry):
        return None
    points = _positions(points, "points")
    receivers = _positions(receivers, "receivers")
    times = _times(times)
    if receivers.shape != (len(times), 3):
        raise ValueError("receivers need one position per output time")
    _sampling(sample_rate, receiver_at)
    receiver = _sampled(receiver_at, times)
    return points, receiver, times, _track(track_geometry.pose)


def _prepared(points, receivers, times, receiver_at, sample_rate,
              track_geometry):
    essential = _essential_inputs(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
    if essential is None:
        return None
    points, receiver, times, track = essential
    current = _positions(
        track_geometry.current(points, times), "current source")
    return points, receiver, times, current, track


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


def _gpu_distance(runtime, prepared, ratio, sample_rate, minimum):
    torch, wp, _ = runtime
    from . import radiation_moving_geometry_warp_kernels as kernels

    points, receiver, times, current, track = prepared
    device = wp.get_device(f"cuda:{torch.cuda.current_device()}")
    arrays = [wp.array(np.ascontiguousarray(value), dtype=wp.float64,
                       device=device) for value in (
                           track, points, receiver, times, current, ratio)]
    shape = current.shape
    distances = wp.empty(shape, dtype=wp.float64, device=device)
    flags = wp.zeros(shape, dtype=wp.int32, device=device)
    wp.launch(kernels.moving_distances, dim=shape[0] * shape[1],
              inputs=arrays + [sample_rate, minimum, distances, flags],
              device=device)
    wp.synchronize()
    if bool(np.any(flags.numpy())):
        return None
    return distances.numpy()


def _valid_ratio(ratio):
    return bool(np.all(np.isfinite(ratio)) and np.all(ratio < 1.0))


def _attempt_inputs(points, receivers, times, receiver_at, sample_rate,
                    track_geometry, minimum):
    prepared = _prepared(points, receivers, times, receiver_at, sample_rate,
                         track_geometry)
    if prepared is None:
        return None
    ratio = _ratio(prepared[3], sample_rate,
                   track_geometry.minimum_hold_steps)
    if not _valid_ratio(ratio):
        return None
    return _attempt_payload(prepared, ratio, minimum)


def _attempt_payload(prepared, ratio, minimum):
    current = _current_distance(prepared[3], prepared[1])
    if current is None:
        return None
    current = np.maximum(current, minimum)
    return prepared[:3] + (current, prepared[4]), ratio


def _attempt(points, receivers, times, receiver_at, sample_rate,
             track_geometry, minimum):
    from .radiation_warp import _load_runtime

    payload = _attempt_inputs(points, receivers, times, receiver_at,
                              sample_rate, track_geometry, minimum)
    if payload is None:
        return None
    runtime = _load_runtime()
    if runtime is None:
        return None
    prepared, ratio = payload
    return _gpu_distance(runtime, prepared, ratio, sample_rate, minimum)


def _record(distance, timings):
    if distance is None:
        return None
    if timings is not None:
        timings.update(backend="warp")
    return distance


def moving_distance(points, receivers, times, receiver_at, sample_rate,
                    track_geometry, *, minimum_distance=0.0,
                    min_elements=None, timings=None):
    """Return moving-source distances, or None for the CPU solver."""
    if not _eligible(points, times, min_elements):
        return None
    from .radiation_budget import Budget, fp64_bytes

    shape = (len(points), len(times))
    Budget(host=3 * fp64_bytes(shape),
           device=3 * fp64_bytes(shape)).checked()
    try:
        distance = _attempt(points, receivers, times, receiver_at,
                            sample_rate, track_geometry, minimum_distance)
    except Exception:
        return None
    return _record(distance, timings)


def dispatch_moving_distance(points, receivers, times, receiver_at,
                             sample_rate, track_geometry, *,
                             minimum_distance=0.0):
    """Try the moving-source GPU kernel, then the shared CPU solver."""
    distance = moving_distance(
        points, receivers, times, receiver_at, sample_rate, track_geometry,
        minimum_distance=minimum_distance)
    if distance is not None:
        return distance
    from .radiation_geometry_warp import cpu_tracked_distance

    return cpu_tracked_distance(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
