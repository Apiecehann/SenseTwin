"""Retarded geometry for sample-aligned listener propagation."""
from __future__ import annotations

import numpy as np

from ..core.constants import SR

_MIN_DISTANCE_M = 1.0e-6


def source_track(source, n: int):
    values = np.asarray(source, dtype=float)
    if values.shape == (3,):
        return np.broadcast_to(values, (n, 3))
    if values.shape == (n, 3) and np.all(np.isfinite(values)):
        return values
    raise ValueError("source position must be a finite point or sample track")


def sample_positions(positions, indices):
    return np.column_stack([
        np.interp(indices, np.arange(len(positions)), positions[:, axis])
        for axis in range(3)
    ])


def retarded_geometry(source, listener, n: int, span=None):
    """Solve emission time over a full clip or one absolute-time span."""
    from ..physics.retarded_time import solve_retarded_geometry

    start, stop = (0, n) if span is None else span
    full_positions = source_track(source, n)
    positions = full_positions[start:stop]
    times = (np.arange(stop - start, dtype=float) + start) / SR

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
    full_positions = np.broadcast_to(positions[0], (n, 3)).copy()
    full_positions[start:stop] = positions

    def source_at(values):
        return sample_positions(full_positions, values * SR)

    distance, retarded = solve_retarded_geometry(
        source_at, listener.receiver_at, times, SR, positions,
        listener.positions[start:stop], minimum_distance=_MIN_DISTANCE_M)
    return distance, retarded * SR
