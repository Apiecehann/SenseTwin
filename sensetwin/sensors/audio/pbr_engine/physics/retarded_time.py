"""Shared retarded-time geometry for modal and compact propagation."""
from __future__ import annotations

import numpy as np

from ..core.constants import C_AIR

_FIXED_POINT_LIMIT = 32
_BISECTION_LIMIT = 64
_TIME_TOLERANCE_S = 1.0e-10 / 48_000.0


class RetardedTimeError(ValueError):
    """The source/receiver tracks have no resolved retarded geometry."""


def solve_retarded_geometry(source_at, receiver_at, times, sample_rate,
                            source_now, receiver_now, *, minimum_distance=0.0,
                            reject_zero=False):
    """Return distances and emission times for endpoint-clamped tracks."""
    times, source_now, receiver_now = _inputs(
        times, sample_rate, source_now, receiver_now)
    ratio = _speed_bound(source_now, receiver_now, sample_rate)
    if not np.isfinite(ratio) or ratio >= 1.0:
        raise RetardedTimeError("retarded geometry needs subsonic track motion")
    current = _distances(
        source_now - receiver_now, minimum_distance, reject_zero)
    retarded = times - current / C_AIR
    distance, retarded = _fixed_point(
        source_at, receiver_at, times, retarded, current,
        minimum_distance, reject_zero)
    pending = ~_converged(times, retarded, distance)
    if np.any(pending):
        distance, retarded = _fallback(
            source_at, receiver_at, times, source_now, receiver_now,
            sample_rate, distance, retarded, current, pending,
            minimum_distance, reject_zero)
        _check_residual(source_at, receiver_at, times, distance, retarded,
                        minimum_distance, reject_zero)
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


def _geometry(source_at, receiver_at, times, minimum_distance, reject_zero):
    source = np.asarray(source_at(times), dtype=float)
    receiver = np.asarray(receiver_at(times), dtype=float)
    _check_positions(source, receiver)
    return _distances(source - receiver, minimum_distance, reject_zero)


def _fixed_point(source_at, receiver_at, times, retarded, current,
                 minimum_distance, reject_zero):
    distance = _geometry(
        source_at, receiver_at, retarded, minimum_distance, reject_zero)
    pending = ~_converged(times, retarded, distance)
    for _ in range(_FIXED_POINT_LIMIT):
        if not np.any(pending):
            break
        distance, retarded, pending = _advance_fixed_point(
            source_at, receiver_at, times, retarded, distance, pending,
            minimum_distance, reject_zero)
    return distance, retarded


def _advance_fixed_point(source_at, receiver_at, times, retarded, distance,
                         pending, minimum_distance, reject_zero):
    updated = times - distance / C_AIR
    done = np.abs(updated - retarded) < _TIME_TOLERANCE_S
    pending = pending & ~done
    if not np.any(pending):
        return distance, retarded, pending
    retarded = np.where(pending, updated, retarded)
    distance = _geometry(
        source_at, receiver_at, retarded, minimum_distance, reject_zero)
    return distance, retarded, pending


def _converged(times, retarded, distance):
    return np.abs(times - retarded - distance / C_AIR) < _TIME_TOLERANCE_S


def _speed_bound(source_now, receiver_now, sample_rate):
    source = _maximum_speed(source_now, sample_rate)
    receiver = _maximum_speed(receiver_now, sample_rate)
    return (source + receiver) / C_AIR


def _maximum_speed(track, sample_rate):
    if track.shape[-2] < 2:
        return 0.0
    steps = np.diff(track, axis=-2)
    distances = np.linalg.norm(steps, axis=-1)
    return float(np.max(distances)) * sample_rate


def _fallback(source_at, receiver_at, times, source_now, receiver_now,
              sample_rate, distance, retarded, current, pending,
              minimum_distance, reject_zero):
    ratio = _speed_bound(source_now, receiver_now, sample_rate)
    if not np.isfinite(ratio) or ratio >= 1.0:
        raise RetardedTimeError("retarded geometry needs subsonic track motion")
    low = current / (1.0 + ratio)
    high = current / (1.0 - ratio)
    low, high = _bracket(
        source_at, receiver_at, times, low, high, pending,
        minimum_distance, reject_zero)
    for _ in range(_BISECTION_LIMIT):
        middle = 0.5 * (low + high)
        residual = _residual(
            source_at, receiver_at, times, middle,
            minimum_distance, reject_zero)
        low = np.where(pending & (residual <= 0.0), middle, low)
        high = np.where(pending & (residual > 0.0), middle, high)
    distance = np.where(pending, 0.5 * (low + high), distance)
    retarded = np.where(pending, times - distance / C_AIR, retarded)
    return distance, retarded


def _bracket(source_at, receiver_at, times, low, high, pending,
             minimum_distance, reject_zero):
    lower = _residual(source_at, receiver_at, times, low,
                      minimum_distance, reject_zero)
    upper = _residual(source_at, receiver_at, times, high,
                      minimum_distance, reject_zero)
    tolerance = 1.0e-12 * np.maximum(1.0, high)
    valid = ((lower <= tolerance) & (upper >= -tolerance) & pending)
    if not np.all(valid[pending]):
        raise RetardedTimeError("retarded geometry has no valid root bracket")
    return low, high


def _residual(source_at, receiver_at, times, distance,
              minimum_distance, reject_zero):
    retarded = times - distance / C_AIR
    actual = _geometry(
        source_at, receiver_at, retarded, minimum_distance, reject_zero)
    return distance - actual


def _check_residual(source_at, receiver_at, times, distance, retarded,
                    minimum_distance, reject_zero):
    actual = _geometry(
        source_at, receiver_at, retarded, minimum_distance, reject_zero)
    residual = np.abs(times - retarded - actual / C_AIR)
    tolerance = _TIME_TOLERANCE_S + _roundoff_tolerance(times)
    if not np.all(np.isfinite(residual)) or np.any(residual >= tolerance):
        raise RetardedTimeError(
            f"retarded geometry did not converge: {float(np.max(residual))} s")


def _roundoff_tolerance(times):
    """Allow only floating-point evaluation noise, not solver residual."""
    scale = np.maximum(1.0, np.abs(times))
    return 32.0 * np.finfo(float).eps * scale
