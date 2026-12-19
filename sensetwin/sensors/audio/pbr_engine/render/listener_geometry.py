"""Retarded geometry for sample-aligned listener propagation."""
from __future__ import annotations

import numpy as np

from ..core.constants import C_AIR, SR
from .listener import ListenerContext

_MIN_DISTANCE_M = 1.0e-6


def source_track(source, n: int):
    values = np.asarray(source, dtype=float)
    if values.shape == (3,):
        return np.broadcast_to(values, (n, 3))
    if values.shape == (n, 3) and np.all(np.isfinite(values)):
        return values
    raise ValueError("source position must be a finite point or sample track")


def sample_positions(positions, indices, start=0):
    axis = np.arange(start, start + len(positions), dtype=float)
    return np.column_stack([
        np.interp(indices, axis, positions[:, component])
        for component in range(3)
    ])


def fixed_distance(source, listener, n):
    """Return a scalar only for a point and a fixed, full receiver track."""
    if type(listener) is not ListenerContext or not listener._static_positions:
        return None
    if listener._parent_context is not None or len(listener.positions) != n:
        return None
    return _point_distance(source, listener.positions[0])


def _point_distance(source, receiver):
    point = np.asarray(source, dtype=float)
    if point.shape != (3,):
        return None
    offset = point - receiver
    distance = np.sqrt(np.sum(offset * offset))
    if not np.isfinite(distance):
        return None
    return max(distance, _MIN_DISTANCE_M)


def retarded_geometry(source, listener, n: int, span=None):
    """Solve emission time over a full clip or one absolute-time span."""
    from ..physics.retarded_time import solve_retarded_geometry

    start, stop = (0, n) if span is None else span
    times = (np.arange(stop - start, dtype=float) + start) / SR
    fixed = fixed_distance(source, listener, n)
    if fixed is not None and 0 <= start <= stop <= n:
        return np.full(times.shape, fixed), (times - fixed / C_AIR) * SR
    full_positions = source_track(source, n)
    positions = full_positions[start:stop]

    def source_at(values):
        return sample_positions(full_positions, values * SR)

    distance, retarded = solve_retarded_geometry(
        source_at, listener.receiver_at, times, SR, positions,
        listener.positions[start:stop], minimum_distance=_MIN_DISTANCE_M)
    return distance, retarded * SR


def retarded_span(source, listener, n: int, span):
    """Solve a held source track over one absolute-time sample span."""
    from ..physics.retarded_time import solve_retarded_geometry

    start, stop = span
    positions = np.asarray(source, dtype=float)
    times = (np.arange(stop - start, dtype=float) + start) / SR
    if not 0 <= start <= stop <= n:
        raise ValueError("source span must lie within the clip")
    if positions.shape != (stop - start, 3):
        raise ValueError("source positions must align with the span")

    def source_at(values):
        # Emission never follows reception. Earlier queries clamp to the
        # first held pose. Keep the absolute axis for exact interpolation.
        return sample_positions(positions, values * SR, start)

    distance, retarded = solve_retarded_geometry(
        source_at, listener.receiver_at, times, SR, positions,
        listener.positions[start:stop], minimum_distance=_MIN_DISTANCE_M)
    return distance, retarded * SR
