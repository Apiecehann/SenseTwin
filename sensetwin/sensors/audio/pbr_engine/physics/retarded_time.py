"""Retarded geometry with source emission and current receiver times."""
from __future__ import annotations

import numpy as np

from ..core.constants import C_AIR
from ..core.numeric import numeric

_FIXED_POINT_LIMIT = 32
_BISECTION_LIMIT = 64
_TIME_TOLERANCE_S = 1.0e-10 / 48_000.0


class RetardedTimeError(ValueError):
    """The source/receiver tracks have no resolved retarded geometry."""


def solve_retarded_geometry(
        source_at, receiver_at, times, sample_rate, source_now, receiver_now,
        *, minimum_distance=0.0, reject_zero=False, geometry_at=None,
        source_hold=None, source_travel_bound=None):
    """Solve R=||xs(t-R/c)-xr(t)|| with endpoint-clamped tracks.

    ``source_at`` is evaluated only at candidate emission times. The receiver
    is sampled once at the current output ``times`` and held fixed while each
    root is solved. ``source_now`` and ``receiver_now`` are those current-time
    positions, including any leading source-node broadcast dimensions.
    ``geometry_at(emission_times, receive_times)`` may explicitly evaluate a
    local-frame distance while ``source_now`` remains in the speed-bound frame.
    For a validated subsonic track extending before the receive window,
    ``source_travel_bound`` bounds total source displacement in metres.
    """
    times, source_now, receiver_now = _inputs(
        times, sample_rate, source_now, receiver_now)
    _source_speed_bound(source_now, sample_rate, source_hold)
    receiver = _current_receiver(receiver_at, times)
    geometry = _geometry_callback(
        source_at, receiver, times, geometry_at, minimum_distance, reject_zero)
    current = _distances(
        source_now - receiver_now, minimum_distance, reject_zero)
    retarded = times - current / C_AIR
    distance, retarded = _fixed_point(geometry, times, retarded)
    pending = ~_converged(times, retarded, distance)
    if np.any(pending):
        bracket_ratio, travel = _bracket_bound(
            source_now, sample_rate, source_travel_bound)
        distance, retarded = _fallback(
            geometry, times, bracket_ratio, travel, current, distance,
            retarded, pending)
        _check_residual(geometry, times, retarded)
    return distance, retarded


def _inputs(times, sample_rate, source_now, receiver_now):
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample_rate must be finite and positive")
    times = np.asarray(times, dtype=float)
    source_now = np.asarray(source_now, dtype=float)
    receiver_now = np.asarray(receiver_now, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)):
        raise ValueError("times must be a finite one-dimensional array")
    _check_positions(source_now, receiver_now)
    return times, source_now, receiver_now


def _current_receiver(receiver_at, times):
    receiver = np.asarray(receiver_at(times), dtype=float)
    _check_positions(receiver)
    if receiver.shape != times.shape + (3,):
        raise ValueError(
            "receiver_at must return one position per output time")
    return receiver


def _check_positions(*tracks):
    for track in tracks:
        _check_position_shape(track)
        if not np.all(np.isfinite(track)):
            raise ValueError("position tracks must be finite")


def _check_position_shape(track):
    if track.ndim < 1 or track.shape[-1] != 3:
        raise ValueError("position tracks must end in three coordinates")


def _distances(offset, minimum_distance, reject_zero):
    if not offset.size:
        return np.empty(offset.shape[:-1])
    try:
        distance = numeric(955, [0.], offset, offset.size // 3)
    except RuntimeError as exc:
        raise ValueError("propagation geometry must be finite") from exc
    return _distances_value(distance.reshape(offset.shape[:-1]),
                            minimum_distance, reject_zero)


def _geometry_callback(source_at, receiver, times, geometry_at,
                       minimum_distance, reject_zero):
    if geometry_at is None:
        return lambda emission: _geometry(
            source_at, receiver, emission, minimum_distance, reject_zero)

    def local(emission):
        distance = np.asarray(geometry_at(emission, times), dtype=float)
        return _distances_value(distance, minimum_distance, reject_zero)

    return local


def _distances_value(distance, minimum_distance, reject_zero):
    if reject_zero and np.any(distance <= 0.0):
        raise ValueError("a microphone must be a finite nonzero distance away")
    if not np.all(np.isfinite(distance)):
        raise ValueError("propagation geometry must be finite")
    return np.maximum(distance, minimum_distance)


def _geometry(source_at, receiver, emission_times, minimum_distance,
              reject_zero):
    """Evaluate G(emission, current receive time) with a fixed receiver."""
    source = np.asarray(source_at(emission_times), dtype=float)
    _check_positions(source)
    return _distances(source - receiver, minimum_distance, reject_zero)


def _iteration(times, retarded, distance, mask, initial):
    args = np.stack(np.broadcast_arrays(times, retarded, distance, mask))
    if not args.size:
        return args
    params = [C_AIR, _TIME_TOLERANCE_S, initial]
    return numeric(956, params, args, args.size).reshape(args.shape)


def _fixed_point(geometry, times, retarded):
    distance = geometry(retarded)
    pending = True
    for i in range(_FIXED_POINT_LIMIT):
        updated, pending, _, _ = _iteration(
            times, retarded, distance, pending, i == 0)
        if not np.any(pending):
            break
        retarded = updated
        distance = geometry(retarded)
    return distance, retarded


def _converged(times, retarded, distance):
    _, _, residual, _ = _iteration(times, retarded, distance, True, True)
    return residual < _TIME_TOLERANCE_S


def _source_speed_bound(source_now, sample_rate, hold=None):
    ratio = _maximum_speed(source_now, sample_rate, hold) / C_AIR
    if not np.isfinite(ratio) or ratio >= 1.0:
        raise RetardedTimeError(
            "retarded geometry needs subsonic source motion")
    return ratio


def _motion(track, sample_rate):
    if not track.size:
        return 1, 0., 0., 0.
    return numeric(954, [*track.shape[-2:], sample_rate], track, 4)


def _maximum_speed(track, sample_rate, hold=None):
    minimum, step, speed, _ = _motion(track, sample_rate)
    if track.ndim >= 3:
        return speed
    return step * sample_rate / (minimum if hold is None else hold)


def _minimum_hold_steps(track):
    return int(_motion(track, 1.)[0])


def _bracket_bound(source_now, sample_rate, source_travel_bound=None):
    """Bound continuous paths independently of the physical ZOH correction."""
    if source_travel_bound is not None:
        return 1.0, source_travel_bound
    _, step, _, path = _motion(source_now, sample_rate)
    return 2.0 * step * sample_rate / C_AIR, 2.0 * path


def _fallback(geometry, times, ratio, travel, current, distance, retarded,
              pending):
    low, high = _bracket_limits(ratio, travel, current)
    low, high = _bracket(geometry, times, low, high, pending)
    middle = 0.5 * (low + high)
    emitted = times - middle / C_AIR
    for _ in range(_BISECTION_LIMIT):
        values = np.stack(np.broadcast_arrays(
            times, low, high, pending, geometry(emitted)))
        result = numeric(957, [C_AIR], values, 4*middle.size)
        low, high, middle, emitted = result.reshape(4, *middle.shape)
    return np.where(pending, middle, distance), np.where(
        pending, emitted, retarded)


def _bracket_limits(ratio, travel, current):
    if ratio < 1.0:
        return current / (1.0 + ratio), current / (1.0 - ratio)
    return np.zeros_like(current), current + travel


def _bracket(geometry, times, low, high, pending):
    lower = _residual(geometry, times, low)
    upper = _residual(geometry, times, high)
    tolerance = 1.0e-12 * np.maximum(1.0, high)
    valid = ((lower <= tolerance) & (upper >= -tolerance) & pending)
    if not np.all(valid[pending]):
        raise RetardedTimeError("retarded geometry has no valid root bracket")
    return low, high


def _residual(geometry, times, distance):
    retarded = times - distance / C_AIR
    return distance - geometry(retarded)


def _check_residual(geometry, times, retarded):
    actual = geometry(retarded)
    _, _, residual, tolerance = _iteration(times, retarded, actual, True, True)
    if not np.all(np.isfinite(residual)) or np.any(residual >= tolerance):
        raise RetardedTimeError(
            f"retarded geometry did not converge: {float(np.max(residual))} s")
