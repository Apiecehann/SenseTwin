"""Constructor for the native moving retarded-distance job."""
from __future__ import annotations

import numpy as np

from .native_batch import PbrJobKind, make_job


def moving_distance_job(
        pose_track, points, receivers, times, current, ratios, travel, *,
        sample_rate, minimum_distance=0.0, out_distances=None,
        out_flags=None):
    """Build one moving retarded-distance job and its FP64/int32 outputs."""
    arrays = [np.ascontiguousarray(value, dtype=np.float64) for value in
              (pose_track, points, receivers, times, current, ratios, travel)]
    track, nodes, receiver, clock, distance, ratio, bound = arrays
    shape = (len(nodes), len(clock))
    valid = (track.ndim == 2 and track.shape[1] == 7 and len(track) > 0
             and nodes.ndim == 2 and nodes.shape[1] == 3 and len(nodes) > 0
             and receiver.shape == (len(clock), 3) and clock.ndim == 1
             and distance.shape == shape and ratio.shape == (len(clock),)
             and bound.shape == (len(clock),))
    if not valid:
        raise ValueError("Invalid moving-distance array shapes")
    distances = (np.empty(shape, dtype=np.float64) if out_distances is None
                 else np.ascontiguousarray(out_distances, dtype=np.float64))
    flags = (np.empty(shape, dtype=np.int32) if out_flags is None
             else np.ascontiguousarray(out_flags, dtype=np.int32))
    if distances.shape != shape or flags.shape != shape:
        raise ValueError("Moving-distance outputs have the wrong shape")
    job = make_job(
        PbrJobKind.MOVING_DISTANCE, sample_rate=sample_rate,
        pose_track=track, n_poses=len(track), points=nodes, n_nodes=len(nodes),
        receivers=receiver, n_samples=len(clock), times=clock,
        current=distance, ratios=ratio, travel=bound,
        minimum_distance=minimum_distance,
        out_distances=distances, out_flags=flags)
    return job, distances, flags
