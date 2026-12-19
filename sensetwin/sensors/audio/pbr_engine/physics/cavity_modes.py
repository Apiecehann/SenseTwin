"""Rigid-wall pressure modes with reciprocal boundary work ports."""

from dataclasses import dataclass
from itertools import combinations, product
from typing import Literal

import numpy as np

from ..core.constants import C_AIR, RHO_AIR


@dataclass(frozen=True)
class Port:
    kind: Literal["wall", "aperture"]
    area_m2: float
    mean: np.ndarray

    def __post_init__(self):
        if self.kind not in ("wall", "aperture"):
            raise ValueError("unknown cavity boundary")
        if not 0 < self.area_m2 < np.inf:
            raise ValueError("missing boundary area")


class CavityModes:
    """Unit volume-integral squared shapes, including static compliance."""

    def __init__(self, omega, ports):
        self.omega = np.array(omega, dtype=float)
        self.kinds = tuple(p.kind for p in ports)
        self.area_m2 = np.array([p.area_m2 for p in ports])
        self.mean = np.stack([p.mean for p in ports])
        if self.mean.shape != (len(ports), self.omega.size):
            raise ValueError("incomplete cavity trace")
        if not np.isfinite(self.mean).all():
            raise ValueError("nonfinite trace")
        self.pressure = self.mean * (C_AIR * np.sqrt(RHO_AIR))


class CavityState:
    """Complex coordinates in sqrt(J), real part encodes pressure."""

    def __init__(self, modes: CavityModes):
        self.modes = modes
        self._x = np.zeros_like(modes.omega, dtype=complex)

    @property
    def energy_j(self):
        return 0.5 * np.vdot(self._x, self._x).real

    def _rotation(self, dt_s):
        if not 0 < dt_s < np.inf:
            raise ValueError("invalid cavity timestep")
        half = 0.5 * dt_s * self.modes.omega
        return np.exp(1j * half), np.sinc(half / np.pi)

    def reaction(self, dt_s):
        """Mean resisting force in N as offset + impedance @ speed."""
        phase, gain = self._rotation(dt_s)
        transform = self.modes.area_m2[:, None] * self.modes.pressure
        coupling = transform * gain
        offset = coupling @ (phase * self._x).real
        return offset, 0.5 * dt_s * (coupling @ coupling.T)

    def advance(self, inward_m_s, dt_s):
        """Hold patch speeds constant and return interval mean Pa."""
        v = np.asarray(inward_m_s, dtype=float)
        bank = self.modes
        if v.shape != bank.area_m2.shape or not np.isfinite(v).all():
            raise ValueError("missing inward normal speed")
        phase, gain = self._rotation(dt_s)
        impulse = bank.pressure.T @ (bank.area_m2 * v) * dt_s
        middle = phase * self._x + 0.5 * gain * impulse
        pressure = bank.pressure @ (gain * middle.real)
        self._x = phase * (middle + 0.5 * gain * impulse)
        return pressure


@dataclass(frozen=True)
class Rectangle:
    """Opposite corners of a patch on a box spanning zero to lengths."""

    kind: Literal["wall", "aperture"]
    lower_m: tuple[float, float, float]
    upper_m: tuple[float, float, float]

    def _corners(self):
        corners = np.array([self.lower_m, self.upper_m], dtype=float)
        if corners.shape != (2, 3):
            raise ValueError("expected 3D rectangle corners")
        return corners

    def bounds(self, lengths):
        lo, hi = self._corners()
        if not np.all((0 <= lo) & (lo <= hi) & (hi <= lengths)):
            raise ValueError("patch outside box")
        axis = np.flatnonzero(lo == hi).item()
        if lo[axis] not in (0, lengths[axis]):
            raise ValueError("patch inside box")
        return lo, hi, axis


def _disjoint(first, second):
    lo, hi, axis = first
    start, end, other = second
    if axis != other or lo[axis] != start[axis]:
        return
    overlap = np.minimum(hi, end) - np.maximum(lo, start)
    if np.all(np.delete(overlap, axis) > 0):
        raise ValueError("overlapping patches")


def _trace(kind, bounds, wave, scale):
    lo, hi, axis = bounds
    size = hi - lo
    center = (hi + lo) / 2
    spread = np.sinc(wave * size / (2 * np.pi))
    mean = scale * np.prod(np.cos(wave * center) * spread, axis=1)
    return Port(kind, np.prod(np.delete(size, axis)), mean)


def _dimensions(lengths_m, cutoff_hz):
    lengths = np.asarray(lengths_m, dtype=float)
    if lengths.shape != (3,) or not np.all((0 < lengths) & (lengths < np.inf)):
        raise ValueError("missing box dimensions")
    if not 0 < cutoff_hz < np.inf:
        raise ValueError("invalid cavity cutoff")
    return lengths


def box_modes(lengths_m, cutoff_hz, patches):
    """All nonnegative cosine triples through cutoff, zero included."""
    lengths = _dimensions(lengths_m, cutoff_hz)
    bounds = [p.bounds(lengths) for p in patches]
    for first, second in combinations(bounds, 2):
        _disjoint(first, second)
    return _cosines(lengths, cutoff_hz, patches, bounds)


def _cosines(lengths, cutoff, patches, bounds):
    counts = np.floor(2 * lengths * cutoff / C_AIR).astype(int) + 1
    triples = np.array(list(product(*map(range, counts))))
    cycles = triples / (2 * lengths)
    hz = C_AIR * np.linalg.norm(cycles, axis=1)
    order = np.argsort(hz, kind="stable")
    keep = order[hz[order] <= cutoff]
    wave = 2 * np.pi * cycles[keep]
    factors = 2.0 ** np.count_nonzero(wave, axis=1)
    scale = np.sqrt(factors / lengths.prod())
    ports = [
        _trace(p.kind, b, wave, scale)
        for p, b in zip(patches, bounds, strict=True)
    ]
    return CavityModes(2 * np.pi * hz[keep], ports)
