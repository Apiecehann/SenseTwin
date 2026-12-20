"""Fused double-precision arrival and velocity evaluation on the CPU."""

import numpy as np
import warp as wp

from ..core.constants import C_AIR, SR
from .posed_track import constant_pose
from .radiation_moving_geometry_warp_kernels import _pose, _rotate_inverse
from .retarded_time import _FIXED_POINT_LIMIT, _TIME_TOLERANCE_S

_D = wp.float64
_V = wp.vec3d
_Track = wp.array(dtype=_D, ndim=2)
_Vector = wp.array(dtype=_V)
_Modes = wp.array(dtype=wp.vec4d)
_Local = wp.array(dtype=_V, ndim=2)
_States = wp.array(dtype=wp.vec2d, ndim=2)


@wp.func
def _snap(time: _D):
    sample = time * _D(SR)
    nearest = wp.rint(sample)
    if wp.abs(sample - nearest) <= _D(1.e-9):
        return nearest
    return sample


@wp.func
def _endpoint(track: _Track, i: int):
    q = wp.vec4d(track[i, 3], track[i, 4], track[i, 5], track[i, 6])
    return track[i, 0], track[i, 1], track[i, 2], q


@wp.func
def _local(track: _Track, receiver: _V, sample: _D):
    x, y, z, q = _pose(track, sample)
    return _rotate_inverse(receiver - _V(x, y, z), q)


@wp.func
def _at_endpoint(track: _Track, receiver: _V, index: int):
    x, y, z, q = _endpoint(track, index)
    return _rotate_inverse(receiver - _V(x, y, z), q)


@wp.func
def _position(track: _Track, receiver: _V, sample: _D,
              local: _Local, row: int):
    if sample <= _D(0.0):
        return local[row, 0]
    if sample >= _D(track.shape[0] - 1):
        return local[row, 1]
    return _local(track, receiver, sample)


@wp.kernel(enable_backward=False)
def _transform(track: _Track, receivers: _Vector,
               times: wp.array(dtype=_D), local: _Local):
    row = wp.tid()
    receiver = receivers[row]
    local[row, 0] = _at_endpoint(track, receiver, 0)
    local[row, 1] = _at_endpoint(track, receiver, track.shape[0] - 1)
    local[row, 2] = _position(track, receiver, _snap(times[row]), local, row)


@wp.func
def _distance(track: _Track, point: _V, receiver: _V, time: _D,
              local: _Local, row: int):
    position = _position(track, receiver, _snap(time), local, row)
    return wp.length(position - point)


@wp.func
def _root(track: _Track, point: _V, receiver: _V, now: _D,
          local: _Local, row: int):
    initial = wp.length(local[row, 2] - point)
    time = now - initial / _D(C_AIR)
    if track.shape[0] == 1:
        return _solution(now, time, initial)
    return _iterate(track, point, receiver, now, local, row, time)


@wp.func
def _iterate(track: _Track, point: _V, receiver: _V, now: _D,
             local: _Local, row: int, time: _D):
    distance = _distance(track, point, receiver, time, local, row)
    limit = int(_FIXED_POINT_LIMIT)
    for iteration in range(limit):
        update = now - distance / _D(C_AIR)
        if wp.abs(update - time) < _D(_TIME_TOLERANCE_S):
            break
        time = update
        distance = _distance(track, point, receiver, time, local, row)
    return _solution(now, time, distance)


@wp.func
def _solution(now: _D, time: _D, distance: _D):
    residual = now - time - distance / _D(C_AIR)
    return distance, _snap(time), wp.abs(residual) < _D(_TIME_TOLERANCE_S)


@wp.func
def _sinc(dt: _D, phase: _D):
    if phase == _D(0.0):
        return dt
    return dt * (wp.sin(phase) / phase)


@wp.func
def _velocity(mode: wp.vec4d, state: wp.vec2d, dt: _D):
    phase = mode[2] * dt
    b = _sinc(dt, phase)
    a = wp.cos(phase) + mode[1] * b
    decay = wp.exp(-mode[1] * dt)
    return (state[0] * (decay * a)
            + state[1] * (decay * (mode[0] * b)))


@wp.func
def _mix(modes: _Modes, states: _States, gains: _Track,
         node: int, sample: _D):
    index = int(sample)
    dt = (sample - _D(index)) / _D(SR)
    pressure = _D(0.0)
    for i in range(modes.shape[0]):
        if gains[i, node] == _D(0.0) and modes[i][3] > _D(0.0):
            continue
        velocity = _velocity(modes[i], states[i, index], dt)
        pressure += gains[i, node] * velocity
    return pressure


@wp.func
def _evaluate(track: _Track, point: _V, receivers: _Vector,
              times: wp.array(dtype=_D), modes: _Modes,
              states: _States, gains: _Track, node: int, row: int,
              local: _Local):
    distance, sample, ok = _root(track, point, receivers[row], times[row],
                                 local, row)
    if not ok:
        return _D(-1.0), _D(0.0)
    if sample >= _D(states.shape[1]):
        return _D(0.0), _D(0.0)
    closing = row == receivers.shape[0] - 1
    return _pressure(modes, states, gains, node, sample, distance, closing)


@wp.func
def _pressure(modes: _Modes, states: _States, gains: _Track,
              node: int, sample: _D, distance: _D, closing: bool):
    if closing or sample < _D(0.0):
        return _D(closing), _D(0.0)
    return _value(modes, states, gains, node, sample, distance)


@wp.func
def _value(modes: _Modes, states: _States, gains: _Track,
           node: int, sample: _D, distance: _D):
    if distance <= _D(0.0):
        return _D(-1.0), _D(0.0)
    value = _mix(modes, states, gains, node, sample)
    return _D(0.0), value / distance


@wp.func
def _overlap(local: _Local, point: _V, times: wp.array(dtype=_D), span: int):
    end = times.shape[0] - 1
    first = wp.length(local[end, 0] - point)
    last = wp.length(local[0, 1] - point)
    if not wp.isfinite(first + last):
        return int(0), _D(-1.0)
    future = first / _D(C_AIR) > times[end] + _D(1.0) / _D(SR)
    past = last / _D(C_AIR) < times[0] - _D(span + 1) / _D(SR)
    return wp.where(future or past, int(0), end + 1), _D(future)


@wp.kernel(enable_backward=False)
def _receive(track: _Track, points: _Vector, receivers: _Vector,
             times: wp.array(dtype=_D), modes: _Modes, states: _States,
             gains: _Track, local: _Local, begin: int, result: _Track):
    index = wp.tid()
    node = begin + index
    point = points[node]
    last = receivers.shape[0] - 1
    # The closing slot records pending (1), done (0) or unresolved (-1).
    count, status = _overlap(local, point, times, states.shape[1])
    result[index, last] = status
    for row in range(count):
        flag, value = _evaluate(track, point, receivers, times, modes,
                                states, gains, node, row, local)
        result[index, row] = value
        if flag != _D(0.0):
            result[index, last] = flag
            return


def _array(values, dtype=_D):
    return wp.array(np.ascontiguousarray(values, dtype=np.float64),
                    dtype=dtype, device="cpu", copy=False)


def prepare(packet, receivers, times):
    w, g = packet.omega, packet.gamma
    # Bound products far below FP64 overflow before skipping zero gains.
    bounded = np.all(np.abs(packet.motion) < 1.e100, axis=1)
    safe = bounded & (np.abs(w) < 1.e100) & (g >= 0)
    modes = np.column_stack((w, g, np.sqrt(w**2 - g**2), safe))
    if not np.any(packet.motion):
        modes = modes[:0]
    states = np.stack((packet.motion.real, packet.motion.imag), axis=-1)
    return (_array(receivers, _V), _array(times), _array(modes, wp.vec4d),
            _array(states, wp.vec2d))


def _track(pose):
    return _array(pose[:1] if constant_pose(pose) else pose)


def pressure(nodes, context, out, width):
    track = _track(nodes.pose)
    receivers, times, _, _ = context
    local = wp.empty((len(out) + 1, 3), dtype=_V, device="cpu")
    wp.launch(_transform, dim=len(out) + 1, device="cpu",
              inputs=[track, receivers, times, local])
    inputs = [track, _array(nodes.points, _V), *context,
              _array(nodes.gains), local]
    pending = False
    scratch = np.zeros_like(out)
    for begin in range(0, len(nodes.points), width):
        count = min(width, len(nodes.points) - begin)
        result = np.zeros((count, len(out) + 1))
        wp.launch(_receive, dim=count, device="cpu",
                  inputs=[*inputs, begin, _array(result)])
        if np.any(result[:, -1] < 0):
            return None
        pending |= bool(np.any(result[:, -1]))
        scratch += result[:, :-1].sum(axis=0)
    out += scratch
    return pending
