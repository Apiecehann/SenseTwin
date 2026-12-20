"""Prepare bounded point-arrival timelines at one receiver position."""

import numpy as np
import warp as wp

from ..core.constants import C_AIR, SR
from .point_flight_cpu import (
    _D, _V, _Local, _Modes, _States, _Track, _Vector, _array, _root,
    _track, _transform, _velocity, prepare as _context,
)

_Wave = wp.array(dtype=_D)
_Indices = wp.array(dtype=wp.int32)


@wp.func
def _span(local: _Local, point: _V, count: int):
    first = wp.length(local[0, 0] - point) / _D(C_AIR) * _D(SR)
    last = wp.length(local[0, 1] - point) / _D(C_AIR) * _D(SR)
    return first, last + _D(count)


@wp.func
def _valid(first: _D, last: _D, capacity: int):
    return (wp.isfinite(first + last) and first > _D(0.0)
            and last < _D(capacity - 2))


@wp.func
def _select(modes: _Modes, gains: _Track, node: int, indices: _Indices):
    size = int(0)
    for i in range(modes.shape[0]):
        if gains[i, node] != _D(0.0):
            indices[size] = i
            size += 1
    return size


@wp.func
def _mix(modes: _Modes, states: _States, gains: _Track,
         node: int, sample: _D, indices: _Indices, size: int):
    index = int(sample)
    dt = (sample - _D(index)) / _D(SR)
    pressure = _D(0.0)
    for j in range(size):
        i = indices[j]
        velocity = _velocity(modes[i], states[i, index], dt)
        pressure += gains[i, node] * velocity
    return pressure


@wp.func
def _contributes(sample: _D, count: int):
    return sample >= _D(0.0) and sample < _D(count)


@wp.func
def _sample(track: _Track, point: _V, receivers: _Vector,
            times: _Wave, modes: _Modes, states: _States,
            gains: _Track, local: _Local, node: int, row: int,
            indices: _Indices, size: int):
    distance, sample, ok = _root(track, point, receivers[row], times[row],
                                 local, row)
    if not ok:
        return False, _D(0.0)
    if not _contributes(sample, states.shape[1]):
        return True, _D(0.0)
    value = _mix(modes, states, gains, node, sample, indices, size)
    return _divide(value, distance)


@wp.func
def _divide(value: _D, distance: _D):
    if distance <= _D(0.0):
        return False, _D(0.0)
    return True, value / distance


@wp.func
def _scatter(track: _Track, point: _V, receivers: _Vector,
             times: _Wave, modes: _Modes, states: _States,
             gains: _Track, local: _Local, wave: _Wave,
             node: int, first: _D, last: _D, indices: _Indices, size: int):
    # Pad both fronts for the root solver's snap at sample boundaries.
    for row in range(int(first), int(last) + 2):
        ok, value = _sample(track, point, receivers, times, modes,
                            states, gains, local, node, row, indices, size)
        if not ok:
            return _D(-1.0)
        wave[row] += value
    return last


@wp.func
def _node(track: _Track, point: _V, receivers: _Vector,
          times: _Wave, modes: _Modes, states: _States,
          gains: _Track, local: _Local, wave: _Wave, node: int,
          indices: _Indices):
    count = states.shape[1]
    first, last = _span(local, point, count)
    if not _valid(first, last, wave.shape[0]):
        return _D(-1.0)
    # A subsonic source cannot reach the receiver within this span.
    size = _select(modes, gains, node, indices)
    if first > _D(count + 1) and size == 0:
        return last
    return _scatter(track, point, receivers, times, modes, states,
                    gains, local, wave, node, first, last, indices, size)


@wp.kernel(enable_backward=False)
def _sum(track: _Track, points: _Vector, receivers: _Vector,
         times: _Wave, modes: _Modes, states: _States,
         gains: _Track, local: _Local, wave: _Wave, stop: _Wave,
         indices: _Indices):
    # One CPU lane owns the output, preserving aperture order.
    end = _D(0.0)
    for node in range(points.shape[0]):
        last = _node(track, points[node], receivers, times, modes,
                     states, gains, local, wave, node, indices)
        if last < _D(0.0):
            stop[0] = _D(-1.0)
            return
        end = wp.max(end, last)
    stop[0] = end


def _surface(nodes, context, wave):
    track = _track(nodes.pose)
    receivers, times, _, _ = context
    local = wp.empty((len(wave), 3), dtype=_V, device="cpu")
    wp.launch(_transform, dim=len(wave), device="cpu",
              inputs=[track, receivers, times, local])
    stop = np.zeros(1)
    indices = wp.empty(len(nodes.gains), dtype=wp.int32, device="cpu")
    inputs = [track, _array(nodes.points, _V), *context,
              _array(nodes.gains), local, _array(wave), _array(stop), indices]
    wp.launch(_sum, dim=1, device="cpu", inputs=inputs)
    return stop[0]


def _bounded(packet):
    return (packet.motion.shape[1] <= 64
            and np.all(np.abs(packet.motion) < 1.e100)
            and np.all((packet.gamma >= 0) & (packet.omega < 1.e100)))


def prepare(packet, location):
    """Return None for unresolved fronts or unsupported geometry."""
    if not _bounded(packet):
        return None
    wave = np.zeros(2048)
    receivers = np.tile(location, (len(wave), 1))
    context = _context(packet, receivers, np.arange(len(wave)) / SR)
    ends = [_surface(nodes, context, wave) for nodes in packet.surfaces]
    if min(ends) < 0:
        return None
    return _finish(wave, max(ends))


def _finish(wave, end):
    # Defer ambiguous closing boundaries to the per-window solver.
    if abs(end - round(end)) <= 2.e-9:
        return None
    samples = wave[:int(np.ceil(end))].copy()
    samples.flags.writeable = False
    return samples
