"""Experimental FP32 moving-source retarded-distance kernels for Warp."""
from __future__ import annotations

import warp as wp

from ..core.constants import C_AIR
from .posed_pose_warp_kernels import _segment_index

TIME_TOLERANCE = 1.0e-6
FIXED_POINT_STEPS = 32
BISECTION_STEPS = 64


@wp.func
def _constant(track: wp.array(dtype=wp.float32, ndim=2),
              start: int, end: int) -> bool:
    for axis in range(7):
        if track[start, axis] != track[end, axis]:
            return False
    return True


@wp.func
def _interpolate_quaternion(start: wp.vec4f, end: wp.vec4f,
                            fraction: wp.float32) -> wp.vec4f:
    fraction = wp.max(wp.float32(0.0), wp.min(wp.float32(1.0), fraction))
    dot = wp.dot(start, end)
    if dot < 0.0:
        end = -end
        dot = -dot
    omega = wp.acos(wp.max(wp.float32(-1.0),
                           wp.min(wp.float32(1.0), dot)))
    sine = wp.sin(omega)
    one = wp.float32(1.0)
    if wp.abs(sine) < wp.float32(1.0e-6):
        value = (one - fraction) * start + fraction * end
    else:
        value = (wp.sin((one - fraction) * omega) * start
                 + wp.sin(fraction * omega) * end) / sine
    return value / wp.sqrt(wp.dot(value, value))


@wp.func
def _aligned_end(start: wp.vec4f, end: wp.vec4f) -> wp.vec4f:
    if wp.dot(start, end) < 0.0:
        return -end
    return end


@wp.func
def _quaternion_value(start: wp.vec4f, end: wp.vec4f,
                      fraction: wp.float32) -> wp.vec4f:
    if fraction <= 0.0:
        return start
    if fraction >= 1.0:
        return _aligned_end(start, end)
    return _interpolate_quaternion(start, end, fraction)


@wp.func
def _quaternion(track: wp.array(dtype=wp.float32, ndim=2),
                index: int, fraction: wp.float32) -> wp.vec4f:
    start = wp.vec4f(track[index, 3], track[index, 4],
                     track[index, 5], track[index, 6])
    end = wp.vec4f(track[index + 1, 3], track[index + 1, 4],
                   track[index + 1, 5], track[index + 1, 6])
    if _constant(track, index, index + 1):
        return start
    return _quaternion_value(start, end, fraction)


@wp.func
def _track_index(count: int, sample: wp.float32) -> int:
    if sample <= 0.0:
        return 0
    if sample >= wp.float32(count - 1):
        return count - 2
    return _segment_index(count, wp.float64(sample))


@wp.func
def _position(track: wp.array(dtype=wp.float32, ndim=2),
              index: int, sample: wp.float32) -> wp.vec3f:
    if sample <= 0.0:
        return wp.vec3f(track[0, 0], track[0, 1], track[0, 2])
    if sample >= wp.float32(track.shape[0] - 1):
        last = track.shape[0] - 1
        return wp.vec3f(track[last, 0], track[last, 1], track[last, 2])
    fraction = sample - wp.float32(index)
    return wp.vec3f(
        track[index, 0]
        + (track[index + 1, 0] - track[index, 0]) * fraction,
        track[index, 1]
        + (track[index + 1, 1] - track[index, 1]) * fraction,
        track[index, 2]
        + (track[index + 1, 2] - track[index, 2]) * fraction)


@wp.func
def _pose(track: wp.array(dtype=wp.float32, ndim=2), sample: wp.float32):
    if track.shape[0] == 1:
        return (wp.vec3f(track[0, 0], track[0, 1], track[0, 2]),
                wp.vec4f(track[0, 3], track[0, 4], track[0, 5], track[0, 6]))
    index = _track_index(track.shape[0], sample)
    return (_position(track, index, sample),
            _quaternion(track, index, sample - wp.float32(index)))


@wp.func
def _distance(track: wp.array(dtype=wp.float32, ndim=2),
              point: wp.vec3f, receiver: wp.vec3f,
              sample_rate: wp.float32, emission: wp.float32) -> wp.float32:
    position, quaternion = _pose(track, emission * sample_rate)
    offset = receiver - position
    vector = wp.vec3f(quaternion[0], quaternion[1], quaternion[2])
    cross = wp.cross(vector, offset)
    local = offset - wp.float32(2.0) * quaternion[3] * cross
    local += wp.float32(2.0) * wp.cross(vector, cross)
    local -= point
    squared = wp.dot(local, local)
    if squared <= 0.0 or not wp.isfinite(squared):
        return wp.float32(-1.0)
    return wp.sqrt(squared)


@wp.func
def _clamped(value: wp.float32, minimum: wp.float32) -> wp.float32:
    if not wp.isfinite(value) or value <= 0.0:
        return wp.float32(-1.0)
    return wp.max(value, minimum)


@wp.func
def _advance(track: wp.array(dtype=wp.float32, ndim=2),
             point: wp.vec3f, receiver: wp.vec3f,
             sample_rate: wp.float32, now: wp.float32,
             distance: wp.float32, retarded: wp.float32,
             minimum: wp.float32):
    if not wp.isfinite(distance) or distance <= 0.0:
        return distance, retarded, True
    updated = now - distance / wp.float32(C_AIR)
    if wp.abs(updated - retarded) < wp.float32(TIME_TOLERANCE):
        return distance, retarded, False
    distance = _clamped(
        _distance(track, point, receiver, sample_rate, updated), minimum)
    return distance, updated, True


@wp.func
def _fixed_point(track: wp.array(dtype=wp.float32, ndim=2),
                 point: wp.vec3f, receiver: wp.vec3f,
                 sample_rate: wp.float32, now: wp.float32,
                 initial: wp.float32, minimum: wp.float32):
    retarded = now - initial / wp.float32(C_AIR)
    distance = _clamped(
        _distance(track, point, receiver, sample_rate, retarded), minimum)
    for _ in range(FIXED_POINT_STEPS):
        distance, retarded, pending = _advance(
            track, point, receiver, sample_rate, now,
            distance, retarded, minimum)
        if not pending:
            return distance, retarded, False
    residual = now - retarded - distance / wp.float32(C_AIR)
    return distance, retarded, wp.abs(residual) >= wp.float32(TIME_TOLERANCE)


@wp.func
def _bracket_value(track: wp.array(dtype=wp.float32, ndim=2),
                   point: wp.vec3f, receiver: wp.vec3f,
                   sample_rate: wp.float32, now: wp.float32,
                   trial: wp.float32, minimum: wp.float32) -> wp.float32:
    actual = _clamped(_distance(
        track, point, receiver, sample_rate,
        now - trial / wp.float32(C_AIR)), minimum)
    return trial - actual


@wp.func
def _valid_bracket(track: wp.array(dtype=wp.float32, ndim=2),
                   point: wp.vec3f, receiver: wp.vec3f,
                   sample_rate: wp.float32, now: wp.float32,
                   low: wp.float32, high: wp.float32,
                   minimum: wp.float32) -> bool:
    tolerance = wp.float32(TIME_TOLERANCE) * wp.max(wp.float32(1.0), high)
    lower = _bracket_value(track, point, receiver, sample_rate, now,
                           low, minimum)
    upper = _bracket_value(track, point, receiver, sample_rate, now,
                           high, minimum)
    return lower <= tolerance and upper >= -tolerance


@wp.func
def _bisect_loop(track: wp.array(dtype=wp.float32, ndim=2),
                 point: wp.vec3f, receiver: wp.vec3f,
                 sample_rate: wp.float32, now: wp.float32,
                 low: wp.float32, high: wp.float32,
                 minimum: wp.float32):
    for _ in range(BISECTION_STEPS):
        middle = wp.float32(0.5) * (low + high)
        value = _bracket_value(track, point, receiver, sample_rate, now,
                               middle, minimum)
        if value <= 0.0:
            low = middle
        else:
            high = middle
    return wp.float32(0.5) * (low + high)


@wp.func
def _bisect(track: wp.array(dtype=wp.float32, ndim=2),
            point: wp.vec3f, receiver: wp.vec3f,
            sample_rate: wp.float32, now: wp.float32,
            low: wp.float32, high: wp.float32, minimum: wp.float32):
    if not _valid_bracket(track, point, receiver, sample_rate, now,
                          low, high, minimum):
        return wp.float32(-1.0), now, True
    distance = _bisect_loop(track, point, receiver, sample_rate, now,
                            low, high, minimum)
    return distance, now - distance / wp.float32(C_AIR), False


@wp.func
def _valid_result(now: wp.float32, retarded: wp.float32,
                  distance: wp.float32) -> bool:
    if distance <= 0.0 or not wp.isfinite(distance):
        return False
    residual = wp.abs(now - retarded - distance / wp.float32(C_AIR))
    tolerance = wp.float32(TIME_TOLERANCE) * wp.max(wp.float32(1.0),
                                                   wp.abs(now))
    return wp.isfinite(residual) and residual < tolerance


@wp.func
def _solve(track: wp.array(dtype=wp.float32, ndim=2),
           point: wp.vec3f, receiver: wp.vec3f,
           sample_rate: wp.float32, now: wp.float32,
           current: wp.float32, ratio: wp.float32,
           minimum: wp.float32):
    distance, retarded, pending = _fixed_point(
        track, point, receiver, sample_rate, now, current, minimum)
    if not pending:
        return distance, retarded, False
    low = current / (wp.float32(1.0) + ratio)
    high = current / (wp.float32(1.0) - ratio)
    return _bisect(track, point, receiver, sample_rate, now,
                   low, high, minimum)


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def moving_distances_fp32(
    tracks: wp.array(dtype=wp.float32, ndim=2),
    points: wp.array(dtype=wp.float32, ndim=2),
    receivers: wp.array(dtype=wp.float32, ndim=2),
    times: wp.array(dtype=wp.float32, ndim=1),
    current: wp.array(dtype=wp.float32, ndim=2),
    ratios: wp.array(dtype=wp.float32, ndim=1),
    sample_rate: wp.float32,
    minimum: wp.float32,
    distances: wp.array(dtype=wp.float32, ndim=2),
    flags: wp.array(dtype=wp.int32, ndim=2),
):
    item = wp.tid()
    node = item % points.shape[0]
    sample = item // points.shape[0]
    now = times[sample]
    ratio = ratios[sample]
    initial = current[node, sample]
    if (not wp.isfinite(initial) or initial <= 0.0
            or not wp.isfinite(ratio) or ratio < 0.0 or ratio >= 1.0):
        flags[node, sample] = 1
        return
    point = wp.vec3f(points[node, 0], points[node, 1], points[node, 2])
    receiver = wp.vec3f(receivers[sample, 0], receivers[sample, 1],
                        receivers[sample, 2])
    distance, retarded, pending = _solve(
        tracks, point, receiver, sample_rate, now, initial, ratio, minimum)
    if pending or not _valid_result(now, retarded, distance):
        flags[node, sample] = 1
        return
    distances[node, sample] = distance
