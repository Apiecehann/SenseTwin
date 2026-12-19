"""Stationary, phase-free Rayleigh taps for verified point histories."""

import numpy as np

from ..core.constants import C_AIR, SR
from .aperture_pose import PosedAperture
from .graph.frame3d_aperture import FrameAperture
from .graph.plate_rigid import _SilentAperture
from .radiation_surfaces import _surfaces
from .radiation_track import _distance
from .radiation_track_effective import _LEAF_CHILDREN


def _leaves(aperture, position, values, rows):
    if isinstance(aperture, _SilentAperture):
        return
    if isinstance(aperture, PosedAperture):
        position = aperture.local_receiver(position)
    yield from _parts(aperture, position, values, rows)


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


def _scatter(taps, distance, gains):
    delay = distance * (SR / C_AIR)
    nearest = np.rint(delay)
    close = abs(delay - nearest) <= 4 * np.spacing(delay)
    delay = np.where(close, nearest, delay)
    first = np.ceil(delay)
    excess = first - delay
    for offset, factor in enumerate((1. + excess, -excess)):
        _combine(taps, first + offset, gains * factor)


def _combine(taps, delays, gains):
    bins, indices = np.unique(delays, return_inverse=True)
    values = np.zeros((len(bins), len(gains)))
    np.add.at(values, indices, gains.T)
    for delay, row in zip(bins, values):
        key = int(delay)
        taps[key] = taps.get(key, 0.) + row


def _component(taps, source, i, receiver):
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
        _scatter(taps, distance, _real(gains))


def _silent(amplitudes):
    if np.any(amplitudes):
        raise ValueError("unsupported point radiation fallback")


def arrivals(source, receiver):
    """Return causal integer offsets and assembled modal velocity gains."""
    taps = {}
    for i in range(len(source.apertures)):
        _component(taps, source, i, receiver)
    scale = source.frequencies * source.scale
    return {d: _real(row * scale) for d, row in taps.items() if np.any(row)}
