"""Receive accepted modal emissions at the current microphone position."""

from dataclasses import dataclass, field, replace
from threading import Lock
from types import MappingProxyType

import numpy as np

from ..core.cache import ByteLRU
from ..core.constants import C_AIR, LOG_RT60_AMPLITUDE_RATIO, SR
from .aperture_pose import PosedAperture
from .point_arrivals import _advance, _leaves, _real, _silent
from .posed_geometry import _TrackGeometry, _rotate
from .posed_track import _snap_samples, pose_at
from .retarded_time import (
    _converged, _fixed_point, solve_retarded_geometry,
)


@dataclass(frozen=True)
class Emission:
    start: int
    motion: np.ndarray
    omega: np.ndarray
    gamma: np.ndarray
    surfaces: tuple
    timelines: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class _Nodes:
    points: np.ndarray
    gains: np.ndarray
    pose: np.ndarray


def _freeze(values):
    result = values.copy()
    result.setflags(write=False)
    return result


def emission(start, compiled, motion, poses, *, locations=None):
    source = compiled.radiation_source
    omega = 2 * np.pi * source.frequencies
    gamma = LOG_RT60_AMPLITUDE_RATIO / compiled.bank.rt60_s
    surfaces = tuple(nodes for i in range(len(source.apertures))
                     for nodes in _surface(source, i, poses, locations))
    packet = Emission(start, _freeze(motion), _freeze(omega),
                      _freeze(gamma), surfaces)
    if locations and _accelerated(packet):
        from .point_flight_fixed import prepare

        waves = {r: prepare(packet, r) for r in locations}
        return replace(packet, timelines=MappingProxyType(waves))
    return packet


_surfaces = ByteLRU()
_lock = Lock()


def _surface(source, i, poses, locations):
    aperture = source.apertures[i]
    if aperture is None or locations is None:
        return tuple(_combined(_nodes(source, i, poses)))
    key = (id(aperture), _key(source.frequencies),
           _key(source.blocks[i]), _key(source.scale))
    with _lock:
        entry = _surfaces.get(key)
    if entry is None:
        nodes = tuple(_combined(_nodes(source, i, poses)))
        with _lock:
            data = tuple((n, _radius(n.points)) for n in nodes)
            _surfaces.put(key, (aperture, data))
        return nodes
    pose = poses[source.component_keys[i].id]
    return tuple(_repose(item, radius, pose) for item, radius in entry[1])


def _key(values):
    return values.shape, values.dtype, values.tobytes()


def _repose(item, radius, pose):
    _subsonic(radius, pose)
    return replace(item, pose=pose)


def _combined(leaves):
    nodes = tuple(leaves)
    if len(nodes) < 2:
        yield from nodes
        return
    points = np.concatenate([n.points for n in nodes])
    gains = np.concatenate([n.gains for n in nodes], axis=1)
    points.setflags(write=False)
    gains.setflags(write=False)
    yield _Nodes(points, gains, nodes[0].pose)


def _base(aperture):
    if isinstance(aperture, PosedAperture):
        return aperture.base
    return aperture


def _nodes(source, i, poses):
    aperture = source.apertures[i]
    if aperture is None:
        _silent(source.fallback_amplitudes[i])
        return
    aperture = _base(aperture)
    pose = poses[source.component_keys[i].id]
    values = source.frequencies
    block = _real(source.blocks[i])
    for surface, _, rows in _leaves(aperture, None, values, block):
        gains = (rows.T @ surface.modes) * surface.weights
        scale = values * source.scale * surface.prefactor
        _subsonic(_radius(surface.points), pose)
        yield _Nodes(_freeze(surface.points),
                     _freeze(_real(gains * scale[:, None])), pose)


def _radius(points):
    return np.max(np.linalg.norm(points, axis=1), initial=0.)


def _subsonic(radius, pose):
    step = np.linalg.norm(np.diff(pose[:, :3], axis=0), axis=1)
    a, b = pose[:-1, 3:], pose[1:, 3:]
    chord = np.minimum(np.linalg.norm(a - b, axis=1),
                       np.linalg.norm(a + b, axis=1))
    angle = 4 * np.arcsin(chord / 2)
    if not np.all(step + radius * angle < C_AIR / SR):
        raise ValueError("expected subsonic point source")


def _roots(points, pose, times, receivers):
    geometry = _TrackGeometry(pose, times, receivers, SR)
    current = geometry.current(points, times)
    distance, emitted = solve_retarded_geometry(
        None, lambda t: receivers, times, SR, current, receivers,
        source_travel_bound=(len(pose) - 1) * C_AIR / SR,
        geometry_at=lambda t, r: geometry.distance(points, t, r))
    return distance, _snap_samples(emitted * SR)


def _front(points, endpoint, receivers):
    local = _rotate(receivers - endpoint[:3], endpoint[3:], inverse=True)
    distance = np.linalg.norm(points[:, None] - local, axis=-1)
    if not np.all(np.isfinite(distance)):
        raise ValueError("propagation geometry must be finite")
    return distance / C_AIR


def _overlap(nodes, times, receivers):
    # Subsonic receivers cross each endpoint wave at most once.
    # Pad by a full sample for snapping and solver roundoff.
    first = _front(nodes.points, nodes.pose[0], receivers[-1:])
    last = _front(nodes.points, nodes.pose[-1], receivers[:1])
    future = first[:, 0] > times[-1] + 1 / SR
    past = last[:, 0] < times[0] - len(nodes.pose) / SR
    return ~future & ~past, bool(np.any(future))


@dataclass
class DirectionalSum:
    response: object
    rotations: np.ndarray
    pressure: np.ndarray

    def add(self, nodes, node, row, samples, receivers, signal):
        position, rotation = pose_at(nodes.pose, samples, 1.)
        source = position + _rotate(nodes.points[node], rotation)
        offset = source - receivers[row]
        direction = offset / np.linalg.norm(offset, axis=1)[:, None]
        local = _rotate(direction, self.rotations[row], inverse=True)
        gain = self.response.taps(local)[:, 0]
        self.pressure += np.bincount(
            row, signal * gain, minlength=len(self.pressure))


def _pressure(packet, nodes, times, receivers, out, polar=None):
    # Preserve block boundaries and node order for reproducible sums.
    width = max(1, 16384 // len(times))
    active, pending = _overlap(nodes, times, receivers)
    for begin in range(0, len(nodes.points), width):
        indices = begin + np.flatnonzero(active[begin:begin + width])
        if len(indices):
            pending |= _block(packet, nodes, indices, times, receivers,
                              out, polar)
    return pending


def _block(packet, nodes, indices, times, receivers, out, polar):
    points = nodes.points[indices]
    pose = nodes.pose
    count = packet.motion.shape[1]
    first = _front(points, pose[0], receivers)
    last = _front(points, pose[-1], receivers)
    early = times < first - 1 / SR
    late = times > last + (count + 1) / SR
    pending = bool(np.any(early[:, -1]))
    node, row = np.nonzero(~early & ~late)
    distance, samples = _candidate_roots(points, pose, times, receivers,
                                         node, row)
    pending |= bool(np.any(samples[row == len(out)] < count))
    valid = (samples >= 0) & (samples < count) & (row < len(out))
    if np.any(valid):
        selected = indices[node[valid]]
        receive = row[valid]
        signal = _mix(packet, nodes.gains, selected, samples[valid],
                      distance[valid])
        out += np.bincount(receive, signal, minlength=len(out))
        if polar is not None:
            polar.add(nodes, selected, receive, samples[valid],
                      receivers, signal)
    return pending


def _candidate_roots(points, pose, times, receivers, node, row):
    # Emission already checked translation plus angular arc for every
    # segment. Each selected pair has its own emission time.
    current = _TrackGeometry(pose, times, receivers, SR).current(points, times)
    offset = current[node, row] - receivers[row]
    initial = times[row] - np.linalg.norm(offset, axis=-1) / C_AIR
    xyz = receivers[row]
    selected = points[node]

    def geometry(emitted):
        position, rotation = pose_at(pose, emitted, SR)
        local = _rotate(xyz - position, rotation, inverse=True)
        return np.linalg.norm(local - selected, axis=-1)

    distance, emitted = _fixed_point(geometry, times[row], initial)
    if np.all(_converged(times[row], emitted, distance)):
        return distance, _snap_samples(emitted * SR)
    distance, samples = _roots(points, pose, times, receivers)
    return distance[node, row], samples[node, row]


def _mix(packet, gains, node, samples, distance):
    if np.any(distance <= 0):
        raise ValueError("expected nonzero microphone distance")
    index = samples.astype(int)
    dt = (samples - index) / SR
    pressure = np.zeros(len(dt))
    for i, (w, g) in enumerate(zip(packet.omega, packet.gamma)):
        state = packet.motion[i, index]
        velocity = (state.conj() * _advance(w, g, dt)).real
        pressure += gains[i, node] * velocity
    return pressure / distance


def _accelerated(packet):
    if sum(len(n.points) for n in packet.surfaces) < 128:
        return False
    squared = packet.omega**2
    return np.all(squared - packet.gamma**2 > 64 * np.finfo(float).eps
                  * squared)


def _cpu(packet, times, receivers, out):
    from . import point_flight_cpu as cpu

    context = cpu.prepare(packet, receivers, times)
    pending = False
    width = max(1, 262144 // len(times))
    for nodes in packet.surfaces:
        status = cpu.pressure(nodes, context, out, width)
        if status is None:
            status = _pressure(packet, nodes, times, receivers, out)
        pending |= status
    return pending


def receive(packet, start, receivers, out, polar=None):
    """Add pressure and report whether any trailing wave remains."""
    times = (np.arange(len(receivers)) + (start - packet.start)) / SR
    if polar is None and _accelerated(packet):
        return _cpu(packet, times, receivers, out)
    pending = False
    for nodes in packet.surfaces:
        pending |= _pressure(packet, nodes, times, receivers, out, polar)
    return pending
