"""FP64 fixed-grid pose interpolation kernels for optional Warp execution."""
from __future__ import annotations

import warp as wp


@wp.func
def _segment_index(count: int, sample: wp.float64) -> int:
    low = int(0)
    high = count
    while low < high:
        middle = (low + high) // 2
        if sample < wp.float64(middle):
            high = middle
        else:
            low = middle + 1
    return wp.max(0, wp.min(low - 1, count - 2))


@wp.func
def _interpolate_axis(track: wp.array(dtype=wp.float64, ndim=2),
                      index: int, sample: wp.float64,
                      axis: int) -> wp.float64:
    value = track[index, axis] + (
        track[index + 1, axis] - track[index, axis]
    ) * (sample - wp.float64(index))
    if sample <= 0.0:
        value = track[0, axis]
    if sample >= wp.float64(track.shape[0] - 1):
        value = track[track.shape[0] - 1, axis]
    return value


@wp.func
def _normalized(value: wp.vec4d) -> wp.vec4d:
    norm = wp.sqrt(value[0] * value[0] + value[1] * value[1]
                   + value[2] * value[2] + value[3] * value[3])
    return value / norm


@wp.func
def _same_rotation(start: wp.vec4d, end: wp.vec4d) -> bool:
    same = (start[0] == end[0] and start[1] == end[1]
            and start[2] == end[2] and start[3] == end[3])
    flipped = (start[0] == -end[0] and start[1] == -end[1]
               and start[2] == -end[2] and start[3] == -end[3])
    return same or flipped


@wp.func
def _aligned(end: wp.vec4d, dot: wp.float64):
    if dot < 0.0:
        return -end, -dot
    return end, dot


@wp.func
def _endpoint_result(start: wp.vec4d, end: wp.vec4d,
                     fraction: wp.float64, result: wp.vec4d) -> wp.vec4d:
    if fraction <= 0.0:
        return start
    if fraction >= 1.0:
        return end
    return result


@wp.func
def _slerp(start: wp.vec4d, end: wp.vec4d,
           fraction: wp.float64) -> wp.vec4d:
    if _same_rotation(start, end):
        return start
    fraction = wp.max(wp.float64(0.0), wp.min(
        wp.float64(1.0), fraction))
    endpoint = end
    end, dot = _aligned(end, start[0] * end[0] + start[1] * end[1]
                        + start[2] * end[2] + start[3] * end[3])
    omega = wp.acos(wp.max(wp.float64(-1.0),
                           wp.min(wp.float64(1.0), dot)))
    sine = wp.sin(omega)
    one = wp.float64(1.0)
    if wp.abs(sine) < wp.float64(1.0e-12):
        result = _normalized((one - fraction) * start + fraction * end)
    else:
        result = (wp.sin((one - fraction) * omega) * start
                  + wp.sin(fraction * omega) * end) / sine
        result = _normalized(result)
    return _endpoint_result(start, endpoint, fraction, result)


@wp.func
def _constant_pose(start: int, end: int,
                   track: wp.array(dtype=wp.float64, ndim=2)) -> bool:
    for axis in range(7):
        if track[start, axis] != track[end, axis]:
            return False
    return True


@wp.func
def _write_constant(item: int, index: int,
                    track: wp.array(dtype=wp.float64, ndim=2),
                    positions: wp.array(dtype=wp.float64, ndim=2),
                    quaternions: wp.array(dtype=wp.float64, ndim=2)):
    for axis in range(3):
        positions[item, axis] = track[index, axis]
    for axis in range(4):
        quaternions[item, axis] = track[index, axis + 3]


@wp.func
def _write_varying(item: int, index: int, sample: wp.float64,
                   track: wp.array(dtype=wp.float64, ndim=2),
                   positions: wp.array(dtype=wp.float64, ndim=2),
                   quaternions: wp.array(dtype=wp.float64, ndim=2)):
    for axis in range(3):
        positions[item, axis] = _interpolate_axis(track, index, sample, axis)
    start = wp.vec4d(track[index, 3], track[index, 4],
                    track[index, 5], track[index, 6])
    end = wp.vec4d(track[index + 1, 3], track[index + 1, 4],
                  track[index + 1, 5], track[index + 1, 6])
    value = _slerp(start, end, sample - wp.float64(index))
    for axis in range(4):
        quaternions[item, axis] = value[axis]


@wp.kernel
def sample_poses(
    track: wp.array(dtype=wp.float64, ndim=2),
    samples: wp.array(dtype=wp.float64, ndim=1),
    positions: wp.array(dtype=wp.float64, ndim=2),
    quaternions: wp.array(dtype=wp.float64, ndim=2),
):
    item = wp.tid()
    sample = samples[item]
    index = _segment_index(track.shape[0], sample)
    if _constant_pose(index, index + 1, track):
        _write_constant(item, index, track, positions, quaternions)
        return
    _write_varying(item, index, sample, track, positions, quaternions)
