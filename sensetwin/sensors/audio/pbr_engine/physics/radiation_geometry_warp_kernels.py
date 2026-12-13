"""FP64 static-point/current-receiver distance kernel for Warp."""
from __future__ import annotations

import warp as wp


@wp.kernel
def static_distances(
    points: wp.array(dtype=wp.float64, ndim=2),
    receivers: wp.array(dtype=wp.float64, ndim=2),
    distances: wp.array(dtype=wp.float64, ndim=2),
    flags: wp.array(dtype=wp.int32, ndim=2),
):
    index = wp.tid()
    node = index % points.shape[0]
    sample = index // points.shape[0]
    dx = points[node, 0] - receivers[sample, 0]
    dy = points[node, 1] - receivers[sample, 1]
    dz = points[node, 2] - receivers[sample, 2]
    squared = dx * dx + dy * dy + dz * dz
    distances[node, sample] = wp.sqrt(squared)
    if squared <= 0.0 or not wp.isfinite(squared):
        flags[node, sample] = 1
