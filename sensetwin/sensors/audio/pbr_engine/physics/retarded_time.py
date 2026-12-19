"""Retarded geometry with source emission and current receiver times."""
from __future__ import annotations

import numpy as np

from ..core.constants import C_AIR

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
    squared = np.sum(offset * offset, axis=-1)
    if reject_zero and np.any(squared <= 0.0):
        raise ValueError("a microphone must be a finite nonzero distance away")
    if not np.all(np.isfinite(squared)):
        raise ValueError("propagation geometry must be finite")
    return np.maximum(np.sqrt(squared), minimum_distance)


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


def _fixed_point(geometry, times, retarded):
    distance = geometry(retarded)
    pending = ~_converged(times, retarded, distance)
    for _ in range(_FIXED_POINT_LIMIT):
        if not np.any(pending):
            break
        distance, retarded, pending = _advance_fixed_point(
            geometry, times, retarded, distance, pending)
    return distance, retarded


def _advance_fixed_point(geometry, times, retarded, distance, pending):
    updated = times - distance / C_AIR
    done = np.abs(updated - retarded) < _TIME_TOLERANCE_S
    pending = pending & ~done
    if not np.any(pending):
        return distance, retarded, pending
    retarded = np.where(pending, updated, retarded)
    return geometry(retarded), retarded, pending


def _converged(times, retarded, distance):
    return np.abs(times - retarded - distance / C_AIR) < _TIME_TOLERANCE_S


def _source_speed_bound(source_now, sample_rate, hold=None):
    ratio = _maximum_speed(source_now, sample_rate, hold) / C_AIR
    if not np.isfinite(ratio) or ratio >= 1.0:
        raise RetardedTimeError(
            "retarded geometry needs subsonic source motion")
    return ratio


def _maximum_speed(track, sample_rate, hold=None):
    if track.shape[-2] < 2:
        return 0.0
    steps = np.diff(track, axis=-2)
    distances = np.linalg.norm(steps, axis=-1)
    if track.ndim < 3:
        return _planar_maximum_speed(track, distances, sample_rate, hold)
    holds = _track_step_holds(track)
    return float(np.max(distances * sample_rate / holds))


def _planar_maximum_speed(track, distances, sample_rate, hold):
    hold = _minimum_hold_steps(track) if hold is None else hold
    return float(np.max(distances)) * sample_rate / hold


def _track_step_holds(track):
    rows = np.reshape(track, (-1, track.shape[-2], track.shape[-1]))
    return np.stack([_row_step_holds(row) for row in rows])


def _row_step_holds(row):
    changed = np.flatnonzero(np.any(row[1:] != row[:-1], axis=1)) + 1
    holds = np.ones(len(row) - 1)
    if not len(changed):
        return holds
    bounds = np.concatenate(([0], changed, [len(row)]))
    for index in range(len(changed)):
        holds[bounds[index + 1] - 1] = _change_hold(bounds, index)
    return holds


def _change_hold(bounds, index):
    change = bounds[index + 1]
    left = change - bounds[index]
    right = bounds[index + 2] - change
    if left > 1 and right > 1:
        return min(left, right)
    return 1


def _minimum_hold_steps(track):
    """Shortest ZOH run, excluding interpolated translation and rotation."""
    rows = np.reshape(track, (-1, track.shape[-2], track.shape[-1]))
    minimum = track.shape[-2]
    for row in rows:
        minimum = min(minimum, _row_hold_steps(row))
    return max(minimum, 1)


def _row_hold_steps(row):
    changed = np.flatnonzero(np.any(row[1:] != row[:-1], axis=1)) + 1
    if not len(changed):
        return len(row)
    if _continuous_pose_change(row, changed):
        return 1
    bounds = np.concatenate(([0], changed, [len(row)]))
    return int(np.min(np.diff(bounds)))


def _continuous_pose_change(row, changed):
    """Consecutive motion or quaternion interpolation is not ZOH."""
    if np.any(np.diff(changed) == 1):
        return True
    return row.shape[-1] == 7 and bool(np.any(row[1:, 3:] != row[:-1, 3:]))


def _bracket_bound(source_now, sample_rate, source_travel_bound=None):
    """Bound continuous paths independently of the physical ZOH correction."""
    if source_travel_bound is not None:
        # Sound speed bounds the entire track, including hidden motion.
        return 1.0, source_travel_bound
    if source_now.shape[-2] < 2:
        return 0.0, 0.0
    steps = np.linalg.norm(np.diff(source_now, axis=-2), axis=-1)
    # A sampled quaternion chord can be shorter than its arc by at most pi/2.
    ratio = 2.0 * float(np.max(steps)) * sample_rate / C_AIR
    travel = 2.0 * float(np.max(np.sum(steps, axis=-1)))
    return ratio, travel


def _fallback(geometry, times, ratio, travel, current, distance, retarded,
              pending):
    low, high = _bracket_limits(ratio, travel, current)
    low, high = _bracket(geometry, times, low, high, pending)
    for _ in range(_BISECTION_LIMIT):
        middle = 0.5 * (low + high)
        residual = _residual(geometry, times, middle)
        low = np.where(pending & (residual <= 0.0), middle, low)
        high = np.where(pending & (residual > 0.0), middle, high)
    distance = np.where(pending, 0.5 * (low + high), distance)
    retarded = np.where(pending, times - distance / C_AIR, retarded)
    return distance, retarded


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
    residual = np.abs(times - retarded - actual / C_AIR)
    tolerance = _TIME_TOLERANCE_S + _roundoff_tolerance(times)
    if not np.all(np.isfinite(residual)) or np.any(residual >= tolerance):
        raise RetardedTimeError(
            f"retarded geometry did not converge: {float(np.max(residual))} s")


def _roundoff_tolerance(times):
    """Allow only floating-point evaluation noise, not solver residual."""
    scale = np.maximum(1.0, np.abs(times))
    return 32.0 * np.finfo(float).eps * scale
