"""Fused double-precision arrival and velocity evaluation on the CPU."""

from functools import cache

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
def _clamped_pose(track: _Track, sample: _D):
    if sample <= _D(0.0):
        return _endpoint(track, 0)
    if sample >= _D(track.shape[0] - 1):
        return _endpoint(track, track.shape[0] - 1)
    return _pose(track, sample)


@wp.func
def _distance(track: _Track, point: _V, receiver: _V, time: _D):
    x, y, z, q = _clamped_pose(track, _snap(time))
    local = _rotate_inverse(receiver - _V(x, y, z), q)
    return wp.length(local - point)


@wp.func
def _root(track: _Track, point: _V, receiver: _V, now: _D):
    initial = _distance(track, point, receiver, now)
    time = now - initial / _D(C_AIR)
    distance = _distance(track, point, receiver, time)
    limit = int(_FIXED_POINT_LIMIT)
    for iteration in range(limit):
        update = now - distance / _D(C_AIR)
        if wp.abs(update - time) < _D(_TIME_TOLERANCE_S):
            break
        time = update
        distance = _distance(track, point, receiver, time)
    residual = now - time - distance / _D(C_AIR)
    return distance, _snap(time), wp.abs(residual) < _D(_TIME_TOLERANCE_S)


@wp.func
def _sinc(dt: _D, phase: _D):
    if phase == _D(0.0):
        return dt
    return dt * (wp.sin(phase) / phase)


@wp.func
def _mix(modes: _Vector, states: _States, gains: _Track,
         node: int, sample: _D):
    index = int(sample)
    dt = (sample - _D(index)) / _D(SR)
    pressure = _D(0.0)
    for i in range(modes.shape[0]):
        mode = modes[i]
        phase = mode[2] * dt
        b = _sinc(dt, phase)
        a = wp.cos(phase) + mode[1] * b
        decay = wp.exp(-mode[1] * dt)
        state = states[i, index]
        velocity = (state[0] * (decay * a)
                    + state[1] * (decay * (mode[0] * b)))
        pressure += gains[i, node] * velocity
    return pressure


@wp.func
def _evaluate(track: _Track, point: _V, receivers: _Vector,
              times: wp.array(dtype=_D), modes: _Vector,
              states: _States, gains: _Track, node: int, row: int):
    distance, sample, ok = _root(track, point, receivers[row], times[row])
    if not ok:
        return _D(-1.0), _D(0.0)
    if sample >= _D(states.shape[1]):
        return _D(0.0), _D(0.0)
    closing = row == receivers.shape[0] - 1
    return _pressure(modes, states, gains, node, sample, distance, closing)


@wp.func
def _pressure(modes: _Vector, states: _States, gains: _Track,
              node: int, sample: _D, distance: _D, closing: bool):
    if closing or sample < _D(0.0):
        return _D(closing), _D(0.0)
    return _value(modes, states, gains, node, sample, distance)


@wp.func
def _value(modes: _Vector, states: _States, gains: _Track,
           node: int, sample: _D, distance: _D):
    if distance <= _D(0.0):
        return _D(-1.0), _D(0.0)
    value = _mix(modes, states, gains, node, sample)
    return _D(0.0), value / distance


@wp.func
def _overlap(track: _Track, point: _V, receivers: _Vector,
             times: wp.array(dtype=_D), span: int):
    end = receivers.shape[0] - 1
    close = _D(span) / _D(SR)
    first = _distance(track, point, receivers[end], _D(0.0))
    last = _distance(track, point, receivers[0], close)
    if not wp.isfinite(first + last):
        return int(0), _D(-1.0)
    future = first / _D(C_AIR) > times[end] + _D(1.0) / _D(SR)
    past = last / _D(C_AIR) < times[0] - _D(span + 1) / _D(SR)
    return wp.where(future or past, int(0), end + 1), _D(future)


@wp.kernel(enable_backward=False)
def _receive(track: _Track, points: _Vector, receivers: _Vector,
             times: wp.array(dtype=_D), modes: _Vector, states: _States,
             gains: _Track, begin: int, result: _Track):
    index = wp.tid()
    node = begin + index
    point = points[node]
    last = receivers.shape[0] - 1
    # The closing slot records pending (1), done (0) or unresolved (-1).
    count, status = _overlap(track, point, receivers, times, states.shape[1])
    result[index, last] = status
    for row in range(count):
        flag, value = _evaluate(track, point, receivers, times, modes,
                                states, gains, node, row)
        result[index, row] = value
        if flag != _D(0.0):
            result[index, last] = flag
            return


@cache
def preload():
    wp.load_module(module=__name__, device="cpu")


def _array(values, dtype=_D):
    return wp.array(np.ascontiguousarray(values, dtype=np.float64),
                    dtype=dtype, device="cpu", copy=False)


def prepare(packet, receivers, times):
    w, g = packet.omega, packet.gamma
    modes = np.column_stack((w, g, np.sqrt(w**2 - g**2)))
    if not np.any(packet.motion):
        modes = modes[:0]
    states = np.stack((packet.motion.real, packet.motion.imag), axis=-1)
    return (_array(receivers, _V), _array(times), _array(modes, _V),
            _array(states, wp.vec2d))


def _track(pose):
    return _array(pose[:1] if constant_pose(pose) else pose)


def pressure(nodes, context, out, width):
    inputs = [_track(nodes.pose), _array(nodes.points, _V),
              *context, _array(nodes.gains)]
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
