"""Receive accepted modal emissions at the current microphone position."""

from dataclasses import dataclass

import numpy as np

from ..core.constants import C_AIR, LOG_RT60_AMPLITUDE_RATIO, SR
from .aperture_pose import PosedAperture
from .point_arrivals import _advance, _leaves, _real, _silent
from .posed_geometry import _TrackGeometry
from .posed_track import _snap_samples
from .retarded_time import solve_retarded_geometry


@dataclass(frozen=True)
class Emission:
    start: int
    motion: np.ndarray
    omega: np.ndarray
    gamma: np.ndarray
    surfaces: tuple


@dataclass(frozen=True)
class _Nodes:
    points: np.ndarray
    gains: np.ndarray
    pose: np.ndarray


def _freeze(values):
    result = values.copy()
    result.setflags(write=False)
    return result


def emission(start, compiled, motion, poses):
    source = compiled.radiation_source
    omega = 2 * np.pi * source.frequencies
    gamma = LOG_RT60_AMPLITUDE_RATIO / compiled.bank.rt60_s
    surfaces = tuple(nodes for i in range(len(source.apertures))
                     for nodes in _nodes(source, i, poses))
    return Emission(start, _freeze(motion), _freeze(omega),
                    _freeze(gamma), surfaces)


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
        _subsonic(surface.points, pose)
        yield _Nodes(_freeze(surface.points),
                     _freeze(_real(gains * scale[:, None])), pose)


def _subsonic(points, pose):
    radius = np.max(np.linalg.norm(points, axis=1), initial=0.)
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
        geometry_at=lambda t, r: geometry.distance(points, t, r))
    return distance, _snap_samples(emitted * SR)


def _pressure(packet, nodes, times, receivers, out):
    # Bound the temporary node-by-sample geometry work arrays.
    width = max(1, 16384 // len(times))
    pending = False
    for begin in range(0, len(nodes.points), width):
        part = slice(begin, begin + width)
        distance, samples = _roots(
            nodes.points[part], nodes.pose, times, receivers)
        pending |= bool(np.any(samples[:, -1] < packet.motion.shape[1]))
        _mix(packet, nodes.gains[:, part], samples[:, :-1],
             distance[:, :-1], out)
    return pending


def _mix(packet, gains, samples, distances, out):
    valid = (samples >= 0) & (samples < packet.motion.shape[1])
    node, receive = np.nonzero(valid)
    distance = distances[valid]
    if np.any(distance <= 0):
        raise ValueError("expected nonzero microphone distance")
    index = samples[valid].astype(int)
    dt = (samples[valid] - index) / SR
    pressure = np.zeros(len(dt))
    for i, (w, g) in enumerate(zip(packet.omega, packet.gamma)):
        state = packet.motion[i, index]
        velocity = (state.conj() * _advance(w, g, dt)).real
        pressure += gains[i, node] * velocity
    out += np.bincount(receive, pressure / distance, minlength=len(out))


def receive(packet, start, receivers, out):
    """Add pressure and report whether any trailing wave remains."""
    times = (np.arange(len(receivers)) + (start - packet.start)) / SR
    pending = False
    for nodes in packet.surfaces:
        pending |= _pressure(packet, nodes, times, receivers, out)
    return pending
