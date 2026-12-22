"""Optional FP64 Warp distances for static-source moving receivers."""
from __future__ import annotations

from time import perf_counter

import numpy as np

_MIN_GPU_ELEMENTS = 65_536


def _limit(min_elements):
    return (_MIN_GPU_ELEMENTS if min_elements is None else min_elements)


def _eligible(points, times, min_elements):
    point_shape, time_shape = np.shape(points), np.shape(times)
    if not point_shape or not time_shape:
        return False
    work = point_shape[0] * time_shape[0]
    return work > 0 and work >= _limit(min_elements)


def _track(values, name):
    out = np.asarray(values, dtype=np.float64)
    if out.shape != (len(values), 3):
        raise ValueError(f"{name} must have shape (n, 3)")
    return out


def _finite(out, name):
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite")


def _times(values):
    out = np.asarray(values, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError("times must be one-dimensional")
    _finite(out, "times")
    return out


def _sample_rate(value):
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("sample_rate must be finite and positive")


def _inputs(points, receivers, times, receiver_at, sample_rate):
    points = _track(points, "points")
    receivers = _track(receivers, "receivers")
    times = _times(times)
    if receivers.shape != (len(times), 3):
        raise ValueError("receivers need one position per output time")
    if not callable(receiver_at):
        raise ValueError("receiver_at must be callable")
    _sample_rate(sample_rate)
    _finite(points, "points")
    _finite(receivers, "receivers")
    return points, receivers, times


def _sampled(receiver_at, times):
    receiver = np.asarray(receiver_at(times), dtype=np.float64)
    if receiver.shape != times.shape + (3,):
        raise ValueError(
            "receiver_at must return one position per output time")
    _finite(receiver, "receiver_at positions")
    return receiver


def _valid_output(distance, shape):
    if distance is None:
        return False
    return (distance.shape == shape
            and bool(np.all(np.isfinite(distance)))
            and bool(np.all(distance > 0.0)))


def _gpu_distance(runtime, points, receiver):
    torch, wp, _ = runtime
    from . import radiation_geometry_warp_kernels as kernels

    device = wp.get_device(f"cuda:{torch.cuda.current_device()}")
    host_points = np.ascontiguousarray(points, dtype=np.float64)
    host_receiver = np.ascontiguousarray(receiver, dtype=np.float64)
    point_wp = wp.array(host_points, dtype=wp.float64, device=device)
    receiver_wp = wp.array(host_receiver, dtype=wp.float64, device=device)
    shape = (len(points), len(receiver))
    distance_wp = wp.empty(shape, dtype=wp.float64, device=device)
    flags_wp = wp.zeros(shape, dtype=wp.int32, device=device)
    wp.launch(kernels.static_distances,
              dim=shape[0] * shape[1],
              inputs=[point_wp, receiver_wp, distance_wp, flags_wp],
              device=device)
    wp.synchronize()
    if bool(np.any(flags_wp.numpy())):
        return None
    return distance_wp.numpy()


def _record(timings, backend, started, **metrics):
    if timings is not None:
        timings.clear()
        timings.update(backend=backend,
                       wall_ms=(perf_counter() - started) * 1.0e3,
                       **metrics)


def _attempt(points, receivers, times, receiver_at, sample_rate):
    try:
        points, receivers, times = _inputs(
            points, receivers, times, receiver_at, sample_rate)
        receiver = _sampled(receiver_at, times)
    except ValueError:
        return None
    runtime = _required_runtime()
    try:
        return _gpu_distance(runtime, points, receiver)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            "static radiation geometry backend=warp device=cuda "
            f"failed; reason={error!r}") from error


def _required_runtime():
    from .radiation_warp import _load_runtime

    try:
        runtime = _load_runtime()
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(
            "static radiation geometry backend=warp device=cuda "
            f"unavailable; reason={error!r}") from error
    if runtime is None:
        raise RuntimeError(
            "static radiation geometry backend=warp device=cuda "
            "unavailable; reason=runtime loader returned no runtime")
    return runtime


def static_distance(points, receivers, times, receiver_at, sample_rate, *,
                     minimum_distance=0.0, min_elements=None, timings=None,
                     backend="auto"):
    """Return [node, sample] distances, or None for a CPU-reference request.

    The receiver is sampled once on the host at the supplied current times.
    Small/empty work and invalid geometry may request the CPU solver. An
    unavailable CUDA runtime or GPU execution failure is a hard error.
    """
    if backend not in ("auto", "warp", "numpy"):
        raise ValueError("backend must be 'auto', 'warp' or 'numpy'")
    started = perf_counter()
    if not _use_gpu(points, times, min_elements, backend, timings, started):
        return None
    distance = _attempt(points, receivers, times, receiver_at, sample_rate)
    shape = (len(points), len(times))
    return _finish(distance, shape, minimum_distance, timings, started)


def _use_gpu(points, times, min_elements, backend, timings, started):
    if not _eligible(points, times, min_elements):
        _record(timings, "cpu", started)
        return False
    if backend == "numpy":
        _record(timings, "numpy", started, reason="explicit numpy backend")
        return False
    return True


def _finish(distance, shape, minimum_distance, timings, started):
    if not _valid_output(distance, shape):
        _record(timings, "cpu", started, reason="geometry fallback")
        return None
    if minimum_distance:
        from ..core.numeric import numeric

        distance = numeric(
            706, [minimum_distance], distance, distance.size).reshape(shape)
    _record(timings, "warp", started)
    return distance


def cpu_static_distance(points, receivers, times, receiver_at, sample_rate, *,
                        minimum_distance=0.0):
    """Authoritative static-source fallback with unchanged solver semantics."""
    from .retarded_time import solve_retarded_geometry

    def source_at(emission):
        return np.broadcast_to(points[:, None, :], emission.shape + (3,))

    distance, _ = solve_retarded_geometry(
        source_at, receiver_at, times, sample_rate,
        points[:, None, :], receivers[None, :, :],
        minimum_distance=minimum_distance, reject_zero=True,
        geometry_at=None)
    return distance


def cpu_tracked_distance(points, receivers, times, receiver_at, sample_rate,
                         track_geometry, *, minimum_distance=0.0):
    """Unchanged shared-solver path for moving or explicitly posed sources."""
    from .retarded_time import solve_retarded_geometry

    source_now = track_geometry.current(points, times)

    def geometry_at(emission, receive):
        return track_geometry.distance(points, emission, receive)

    def source_at(emission):
        return np.broadcast_to(points[:, None, :], emission.shape + (3,))

    distance, _ = solve_retarded_geometry(
        source_at, receiver_at, times, sample_rate,
        source_now, receivers[None, :, :],
        minimum_distance=minimum_distance, reject_zero=True,
        geometry_at=geometry_at,
        source_hold=track_geometry.minimum_hold_steps)
    return distance


def dispatch_static_distance(points, receivers, times, receiver_at,
                             sample_rate, *, minimum_distance=0.0):
    """Try static-source GPU geometry before the general CPU solver."""
    distance = static_distance(
        points, receivers, times, receiver_at, sample_rate,
        minimum_distance=minimum_distance)
    if distance is not None:
        return distance
    return cpu_static_distance(
        points, receivers, times, receiver_at, sample_rate,
        minimum_distance=minimum_distance)
