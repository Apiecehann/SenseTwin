"""Stationary, phase-free Rayleigh taps for verified point histories."""

import numpy as np

from ..core.constants import C_AIR, LOG_RT60_AMPLITUDE_RATIO, SR
from .aperture_pose import PosedAperture
from .graph.frame3d_aperture import FrameAperture
from .graph.plate_rigid import _SilentAperture
from .modal_forced_coefficients import _zoh
from .radiation_surfaces import _surfaces
from .radiation_track import _distance
from .radiation_track_effective import _LEAF_CHILDREN


def _leaves(aperture, position, values, rows):
    if isinstance(aperture, _SilentAperture):
        return
    if isinstance(aperture, PosedAperture):
        position = _local(aperture, position)
    yield from _parts(aperture, position, values, rows)


def _local(aperture, position):
    if position is None:
        raise ValueError("unsupported nested point pose")
    return aperture.local_receiver(position)


def _parts(aperture, position, values, rows):
    children = _children(aperture)
    if children is None:
        yield _surface(aperture), position, rows
        return
    for child, indices in children(aperture, values, np.arange(len(rows))):
        yield from _leaves(child, position, values, rows[indices])


def _children(aperture):
    if isinstance(aperture, FrameAperture):
        raise ValueError("unsupported point frame projection")
    return _LEAF_CHILDREN.get(type(aperture))


def _surface(aperture):
    surfaces = _surfaces(aperture, ())
    if not surfaces:
        raise ValueError("unsupported stationary point aperture")
    return surfaces[0]


def _real(values):
    if np.any(np.imag(values)) or not np.isfinite(values).all():
        raise ValueError("expected finite real point radiation")
    return np.real(values)


def _advance(omega, gamma, times):
    # v(t) = a(t) v(0) + b(t) acceleration(0) during a held load.
    delta2 = omega**2 - gamma**2
    if delta2 <= 64 * np.finfo(float).eps * omega**2:
        return [_slow(omega, gamma, t) for t in times]
    delta = np.sqrt(delta2)
    phase = delta * times
    b = times * np.sinc(phase / np.pi)
    a = np.cos(phase) + gamma * b
    return np.exp(-gamma * times) * (a + 1j * omega * b)


def _slow(omega, gamma, time):
    a, b, _, _ = _zoh(omega, gamma, time)
    return complex(a, omega * b)


def _scatter(taps, distance, gains, frequencies, rt60):
    delay = distance * (SR / C_AIR)
    nearest = np.rint(delay)
    close = abs(delay - nearest) <= 4 * np.spacing(delay)
    delay = np.where(close, nearest, delay)
    first = np.ceil(delay)
    times = (first - delay) / SR
    omega = 2 * np.pi * frequencies
    gamma = LOG_RT60_AMPLITUDE_RATIO / rt60
    weights = np.empty_like(gains, dtype=complex)
    for j, (w, g) in enumerate(zip(omega, gamma, strict=True)):
        weights[j] = _advance(w, g, times)
    _combine(taps, first, gains * weights)


def _combine(taps, delays, gains):
    bins, indices = np.unique(delays, return_inverse=True)
    values = np.zeros((len(bins), len(gains)), complex)
    np.add.at(values, indices, gains.T)
    for delay, row in zip(bins, values):
        key = int(delay)
        taps[key] = taps.get(key, 0.) + row


def _component(taps, source, i, receiver, rt60):
    aperture = source.apertures[i]
    if aperture is None:
        _silent(source.fallback_amplitudes[i])
        return
    values = source.frequencies
    block = _real(source.blocks[i])
    for surface, position, rows in _leaves(aperture, receiver, values, block):
        distance = _distance(surface.points - position)
        weights = surface.prefactor * surface.weights / distance
        gains = (rows.T @ surface.modes) * weights
        _scatter(taps, distance, _real(gains), values, rt60)


def _silent(amplitudes):
    if np.any(amplitudes):
        raise ValueError("unsupported point radiation fallback")


def arrivals(source, receiver, rt60):
    """Return offsets and weights for velocity and acceleration/omega."""
    taps = {}
    for i in range(len(source.apertures)):
        _component(taps, source, i, receiver, rt60)
    scale = _real(source.frequencies * source.scale)
    return {d: row * scale for d, row in taps.items() if np.any(row)}
