"""Constructor for the native moving retarded-distance job."""
from __future__ import annotations

import numpy as np

from .native_batch import PbrJobKind, make_job


def _matrix(value, width):
    return value.ndim == 2 and value.shape[1] == width


def _valid_shapes(track, nodes, receiver, clock, distance, ratio, bound):
    shape = (len(nodes), len(clock))
    return all((
        _matrix(track, 7), len(track) > 0,
        _matrix(nodes, 3), len(nodes) > 0,
        receiver.shape == (len(clock), 3), clock.ndim == 1,
        distance.shape == shape, ratio.shape == (len(clock),),
        bound.shape == (len(clock),),
    ))


def _valid_pose(track):
    if not np.all(np.isfinite(track)):
        return False
    norms = np.linalg.norm(track[:, 3:], axis=1)
    return bool(np.all(np.abs(norms - 1.0) <= 1.0e-9))


def _output_array(value, dtype, shape):
    output = (np.empty(shape, dtype=dtype) if value is None
              else np.ascontiguousarray(value, dtype=dtype))
    if output.shape != shape:
        raise ValueError("Moving-distance outputs have the wrong shape")
    return output


def moving_distance_job(
        pose_track, points, receivers, times, current, ratios, travel, *,
        sample_rate, minimum_distance=0.0, out_distances=None,
        out_flags=None, validate_pose=True):
    """Build a job, optionally deferring pose checks to native execution."""
    arrays = [np.ascontiguousarray(value, dtype=np.float64) for value in
              (pose_track, points, receivers, times, current, ratios, travel)]
    track, nodes, receiver, clock, distance, ratio, bound = arrays
    shape = (len(nodes), len(clock))
    if not _valid_shapes(track, nodes, receiver, clock, distance, ratio,
                         bound) or (validate_pose and not _valid_pose(track)):
        raise ValueError("Invalid moving-distance arrays or pose quaternions")
    distances = _output_array(out_distances, np.float64, shape)
    flags = _output_array(out_flags, np.int32, shape)
    job = make_job(
        PbrJobKind.MOVING_DISTANCE, sample_rate=sample_rate,
        pose_track=track, n_poses=len(track),
        points=nodes, n_nodes=len(nodes),
        receivers=receiver, n_samples=len(clock), times=clock,
        current=distance, ratios=ratio, travel=bound,
        minimum_distance=minimum_distance,
        out_distances=distances, out_flags=flags)
    return job, distances, flags


def moving_distances(batch, requests, *, sample_rate, minimum_distance=0.0):
    """Build every descriptor before submitting one synchronous batch."""
    jobs, outputs = [], []
    for request in requests:
        job, distances, flags = moving_distance_job(
            *request, sample_rate=sample_rate,
            minimum_distance=minimum_distance, validate_pose=False)
        jobs.append(job)
        outputs.append((distances, flags))
    if jobs:
        batch.run(jobs)
    return [_result(*pair) for pair in outputs]


def _result(distances, flags):
    return None if np.any(flags) else distances
