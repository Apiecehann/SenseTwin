"""FP64 moving-source posed retarded-distance kernels for Warp."""
from __future__ import annotations

import warp as wp

from ..core.constants import C_AIR
from .posed_pose_warp_kernels import (
    _constant_pose, _interpolate_axis, _segment_index, _slerp,
)


@wp.func
def _pose(track: wp.array(dtype=wp.float64, ndim=2),
          sample: wp.float64):
    if track.shape[0] == 1:
        return track[0, 0], track[0, 1], track[0, 2], wp.vec4d(
            track[0, 3], track[0, 4], track[0, 5], track[0, 6])
    index = _segment_index(track.shape[0], sample)
    if _constant_pose(index, index + 1, track):
        return track[index, 0], track[index, 1], track[index, 2], wp.vec4d(
            track[index, 3], track[index, 4], track[index, 5], track[index, 6])
    position = wp.vec3d(
        _interpolate_axis(track, index, sample, 0),
        _interpolate_axis(track, index, sample, 1),
        _interpolate_axis(track, index, sample, 2))
    start = wp.vec4d(track[index, 3], track[index, 4],
                     track[index, 5], track[index, 6])
    end = wp.vec4d(track[index + 1, 3], track[index + 1, 4],
                   track[index + 1, 5], track[index + 1, 6])
    return position[0], position[1], position[2], _slerp(
        start, end, sample - wp.float64(index))


@wp.func
def _rotate_inverse(value: wp.vec3d, quaternion: wp.vec4d) -> wp.vec3d:
    vector = wp.vec3d(quaternion[0], quaternion[1], quaternion[2])
    cross = wp.cross(vector, value)
    return (value - wp.float64(2.0) * quaternion[3] * cross
            + wp.float64(2.0) * wp.cross(vector, cross))


@wp.func
def _distance(track: wp.array(dtype=wp.float64, ndim=2),
              point: wp.vec3d, receiver: wp.vec3d,
              sample_rate: wp.float64, emission: wp.float64):
    px, py, pz, quaternion = _pose(track, emission * sample_rate)
    offset = _rotate_inverse(
        receiver - wp.vec3d(px, py, pz), quaternion)
    local = offset - point
    squared = wp.dot(local, local)
    if squared <= 0.0 or not wp.isfinite(squared):
        return wp.float64(-1.0)
    return wp.sqrt(squared)


@wp.func
def _positive(value: wp.float64) -> bool:
    return wp.isfinite(value) and value > 0.0


@wp.func
def _clamped(value: wp.float64, minimum: wp.float64) -> wp.float64:
    if not _positive(value):
        return wp.float64(-1.0)
    return wp.max(value, minimum)


@wp.func
def _advance(track: wp.array(dtype=wp.float64, ndim=2),
             point: wp.vec3d, receiver: wp.vec3d,
             sample_rate: wp.float64, now: wp.float64,
             distance: wp.float64, retarded: wp.float64,
             minimum: wp.float64):
    if not _positive(distance):
        return distance, retarded, True
    updated = now - distance / wp.float64(C_AIR)
    tolerance = wp.float64(1.0e-10 / 48000.0)
    if wp.abs(updated - retarded) < tolerance:
        return distance, retarded, False
    distance = _clamped(
        _distance(track, point, receiver, sample_rate, updated), minimum)
    return distance, updated, True


@wp.func
def _fixed_point(track: wp.array(dtype=wp.float64, ndim=2),
                 point: wp.vec3d, receiver: wp.vec3d,
                 sample_rate: wp.float64, now: wp.float64,
                 initial: wp.float64, minimum: wp.float64):
    retarded = now - initial / wp.float64(C_AIR)
    distance = _distance(track, point, receiver, sample_rate, retarded)
    distance = _clamped(distance, minimum)
    for _ in range(32):
        distance, retarded, pending = _advance(
            track, point, receiver, sample_rate, now,
            distance, retarded, minimum)
        if not pending:
            return distance, retarded, False
    residual = now - retarded - distance / wp.float64(C_AIR)
    pending = wp.abs(residual) >= wp.float64(1.0e-10 / 48000.0)
    return distance, retarded, pending


@wp.func
def _valid_bracket(track: wp.array(dtype=wp.float64, ndim=2),
                   point: wp.vec3d, receiver: wp.vec3d,
                   sample_rate: wp.float64, now: wp.float64,
                   low: wp.float64, high: wp.float64,
                   minimum: wp.float64) -> bool:
    tolerance = wp.float64(1.0e-12) * wp.max(wp.float64(1.0), high)
    lower = low - _clamped(_distance(
        track, point, receiver, sample_rate,
        now - low / wp.float64(C_AIR)), minimum)
    upper = high - _clamped(_distance(
        track, point, receiver, sample_rate,
        now - high / wp.float64(C_AIR)), minimum)
    return lower <= tolerance and upper >= -tolerance


@wp.func
def _bisect_step(track: wp.array(dtype=wp.float64, ndim=2),
                 point: wp.vec3d, receiver: wp.vec3d,
                 sample_rate: wp.float64, now: wp.float64,
                 low: wp.float64, high: wp.float64,
                 minimum: wp.float64):
    middle = wp.float64(0.5) * (low + high)
    actual = _clamped(_distance(
        track, point, receiver, sample_rate,
        now - middle / wp.float64(C_AIR)), minimum)
    if middle - actual <= 0.0:
        return middle, high
    return low, middle


@wp.func
def _bisect(track: wp.array(dtype=wp.float64, ndim=2),
            point: wp.vec3d, receiver: wp.vec3d,
            sample_rate: wp.float64, now: wp.float64,
            low: wp.float64, high: wp.float64,
            minimum: wp.float64):
    if not _valid_bracket(track, point, receiver, sample_rate, now,
                          low, high, minimum):
        return wp.float64(-1.0), now, True
    for _ in range(64):
        low, high = _bisect_step(
            track, point, receiver, sample_rate, now, low, high, minimum)
    distance = wp.float64(0.5) * (low + high)
    return distance, now - distance / wp.float64(C_AIR), False


@wp.func
def _valid_result(now: wp.float64, retarded: wp.float64,
                  distance: wp.float64) -> bool:
    if distance <= 0.0 or not wp.isfinite(distance):
        return False
    residual = wp.abs(now - retarded - distance / wp.float64(C_AIR))
    tolerance = (wp.float64(1.0e-10 / 48000.0)
                 + wp.float64(32.0 * 2.220446049250313e-16)
                 * wp.max(wp.float64(1.0), wp.abs(now)))
    return wp.isfinite(residual) and residual < tolerance


@wp.func
def _valid_input(distance: wp.float64, ratio: wp.float64) -> bool:
    return (_positive(distance) and wp.isfinite(ratio)
            and ratio >= 0.0 and ratio < 1.0)


@wp.func
def _solve(track: wp.array(dtype=wp.float64, ndim=2),
           point: wp.vec3d, receiver: wp.vec3d,
           sample_rate: wp.float64, now: wp.float64,
           current: wp.float64, ratio: wp.float64,
           minimum: wp.float64):
    distance, retarded, pending = _fixed_point(
        track, point, receiver, sample_rate, now, current, minimum)
    if pending:
        low = current / (wp.float64(1.0) + ratio)
        high = current / (wp.float64(1.0) - ratio)
        return _bisect(track, point, receiver, sample_rate, now,
                       low, high, minimum)
    return distance, retarded, False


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
    ratio = ratios[sample]
    distance = current[node, sample]
    if not _valid_input(distance, ratio):
        flags[node, sample] = 1
        return
    point = wp.vec3d(points[node, 0], points[node, 1], points[node, 2])
    receiver = wp.vec3d(receivers[sample, 0], receivers[sample, 1],
                        receivers[sample, 2])
    distance, retarded, pending = _solve(
        tracks, point, receiver, sample_rate, now,
        current[node, sample], ratio, minimum)
    if pending or not _valid_result(now, retarded, distance):
        flags[node, sample] = 1
        return
    distances[node, sample] = distance
