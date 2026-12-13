"""GPU current-geometry preparation and retarded moving-distance solve."""
from __future__ import annotations

import warp as wp

from ..core.constants import C_AIR
from .radiation_moving_geometry_warp_kernels import (
    _pose, _rotate_inverse, _solve, _valid_input,
)


@wp.func
def _world(track: wp.array(dtype=wp.float64, ndim=2),
           point: wp.vec3d, sample: wp.float64) -> wp.vec3d:
    px, py, pz, quaternion = _pose(track, sample)
    vector = wp.vec3d(quaternion[0], quaternion[1], quaternion[2])
    cross = wp.cross(vector, point)
    rotated = point + wp.float64(2.0) * quaternion[3] * cross
    rotated += wp.float64(2.0) * wp.cross(
        vector, cross)
    return wp.vec3d(px, py, pz) + rotated


@wp.kernel
def prepare_current(
    tracks: wp.array(dtype=wp.float64, ndim=2),
    points: wp.array(dtype=wp.float64, ndim=2),
    receivers: wp.array(dtype=wp.float64, ndim=2),
    times: wp.array(dtype=wp.float64, ndim=1),
    sample_rate: wp.float64,
    minimum: wp.float64,
    current: wp.array(dtype=wp.float64, ndim=2),
):
    item = wp.tid()
    node = item % points.shape[0]
    sample = item // points.shape[0]
    now = times[sample]
    px, py, pz, quaternion = _pose(tracks, now * sample_rate)
    receiver = wp.vec3d(receivers[sample, 0], receivers[sample, 1],
                        receivers[sample, 2])
    offset = _rotate_inverse(
        receiver - wp.vec3d(px, py, pz), quaternion)
    local = offset - wp.vec3d(points[node, 0], points[node, 1],
                              points[node, 2])
    value = wp.sqrt(wp.dot(local, local))
    current[node, sample] = wp.max(value, minimum)


@wp.kernel
def prepare_ratios(
    tracks: wp.array(dtype=wp.float64, ndim=2),
    points: wp.array(dtype=wp.float64, ndim=2),
    times: wp.array(dtype=wp.float64, ndim=1),
    sample_rate: wp.float64,
    ratios: wp.array(dtype=wp.float64, ndim=1),
):
    sample = wp.tid()
    now = times[sample] * sample_rate
    maximum = wp.float64(0.0)
    for node in range(points.shape[0]):
        point = wp.vec3d(points[node, 0], points[node, 1], points[node, 2])
        first = _world(tracks, point, now)
        second = _world(tracks, point, now + wp.float64(1.0))
        maximum = wp.max(maximum, wp.length(second - first) * sample_rate)
    ratios[sample] = maximum / wp.float64(C_AIR)


@wp.kernel
def broadcast_ratio(
    local: wp.array(dtype=wp.float64, ndim=1),
    ratios: wp.array(dtype=wp.float64, ndim=1),
):
    maximum = wp.float64(0.0)
    for sample in range(local.shape[0]):
        maximum = wp.max(maximum, local[sample])
    for sample in range(local.shape[0]):
        ratios[sample] = maximum


@wp.func
def _valid_solution(now: wp.float64, retarded: wp.float64,
                    value: wp.float64, pending: bool) -> bool:
    if pending or value <= 0.0 or not wp.isfinite(value):
        return False
    residual = wp.abs(now - retarded - value / wp.float64(C_AIR))
    tolerance = wp.float64(1.0e-10 / 48000.0)
    tolerance += wp.float64(32.0 * 2.220446049250313e-16) * wp.max(
        wp.float64(1.0), wp.abs(now))
    return wp.isfinite(residual) and residual < tolerance


@wp.kernel
def moving_distances(
    tracks: wp.array(dtype=wp.float64, ndim=2),
    points: wp.array(dtype=wp.float64, ndim=2),
    receivers: wp.array(dtype=wp.float64, ndim=2),
    times: wp.array(dtype=wp.float64, ndim=1),
    current: wp.array(dtype=wp.float64, ndim=2),
    ratios: wp.array(dtype=wp.float64, ndim=1),
    sample_rate: wp.float64,
    minimum: wp.float64,
    distances: wp.array(dtype=wp.float64, ndim=2),
    flags: wp.array(dtype=wp.int32, ndim=2),
):
    item = wp.tid()
    node = item % points.shape[0]
    sample = item // points.shape[0]
    now = times[sample]
    initial = current[node, sample]
    ratio = ratios[sample]
    if not _valid_input(initial, ratio):
        flags[node, sample] = 1
        return
    point = wp.vec3d(points[node, 0], points[node, 1], points[node, 2])
    receiver = wp.vec3d(receivers[sample, 0], receivers[sample, 1],
                        receivers[sample, 2])
    value, retarded, pending = _solve(
        tracks, point, receiver, sample_rate, now, initial, ratio, minimum)
    if not _valid_solution(now, retarded, value, pending):
        flags[node, sample] = 1
        return
    distances[node, sample] = value
