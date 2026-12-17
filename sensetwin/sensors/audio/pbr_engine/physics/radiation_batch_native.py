"""Existing native moving-distance fallback for non-Warp root brackets."""
from __future__ import annotations

import numpy as np


def native_distance(task):
    """Solve one prepared task through the production native job if bound."""
    from . import radiation_moving_geometry_warp as moving
    from .radiation_moving_geometry_warp import (
        _current_distance, _local_inputs,
    )

    batch = moving._native_batch.get()
    if batch is None:
        return None
    local = _local_inputs(
        task.points, task.receivers, task.times,
        lambda _values: task.receivers, task.sample_rate,
        task.source_geometry)
    if local is None:
        return None
    points, receiver, times, track, base = local
    current = _current_distance(points, base.local_receiver(receiver))
    if current is None:
        return None
    np.maximum(current, task.minimum_distance, out=current)
    ratio, travel = base.bracket_bound
    ratios = np.full(len(times), ratio, dtype=np.float64)
    travels = np.full(len(times), travel, dtype=np.float64)
    from ..render.native_moving_distance import moving_distance_job

    job, distances, flags = moving_distance_job(
        track, points, receiver, times, current, ratios, travels,
        sample_rate=task.sample_rate,
        minimum_distance=task.minimum_distance)
    batch.run([job])
    return None if np.any(flags) else distances.T
