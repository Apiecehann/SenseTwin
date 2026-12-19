"""Causal fixed receiver pressure for calibrated exterior port speeds."""

import numpy as np

from ..core.constants import C_AIR, SR
from ..physics.exterior import Exterior, frequencies, real_array, require


def _fit(hz, transfer, delay, tolerance):
    # First differences impose exact zero static gain on each path.
    phase = -2j * np.pi * hz / SR
    target = transfer * np.exp(-phase * delay)
    basis = np.exp(phase[:, None] * np.arange(5))
    design = -np.diff(basis, axis=1)
    matrix = np.vstack((design.real, design.imag))
    rhs = np.r_[target.real, target.imag]
    # Discard weak singular directions to limit out-of-band gain.
    weights = np.linalg.lstsq(matrix, rhs, rcond=1e-4)[0]
    error = np.abs(design @ weights - target)
    scale = np.maximum(np.abs(target), np.max(np.abs(target)) * 1e-6)
    require(np.all(error <= tolerance * scale),
            "inaccurate pressure transfer fit")
    return np.diff(weights, prepend=0., append=0.)


def _paths(data, distances, tolerance):
    f = frequencies(data.hz)
    require(len(f) >= 4, "insufficient pressure samples")
    h = np.asarray(data.pressure_transfer, complex)
    require(h.shape == (len(f), *distances.shape), "invalid transfer shape")
    require(np.isfinite(h).all(), "nonfinite pressure transfer")
    for mic, port in np.ndindex(distances.shape):
        flight = distances[mic, port] / C_AIR * SR
        require(flight < 2**52, "unresolved receiver delay")
        delay = int(np.ceil(flight))
        taps = _fit(f, h[:, mic, port], delay, tolerance)
        yield mic, port, delay, taps


class ExteriorField:
    """Nearest air distances in receiver by port order, motion at SR."""

    def __init__(self, data: Exterior, distances_m, *, tolerance=.05):
        require(0 < tolerance <= .1, "invalid pressure fit tolerance")
        d = real_array(distances_m)
        require(d.ndim == 2 and d.size > 0, "missing receiver paths")
        require(d.shape[1] == len(data.area_m2), "incorrect port count")
        require((d > 0).all(), "invalid receiver distance")
        self._shape = d.shape
        self._paths = tuple(_paths(data, d, tolerance))
        self._pending = {}
        self._sample = 0

    def advance(self, outward_m_s):
        """Return mean Pa per receiver for the next sample interval."""
        speed = real_array(outward_m_s)
        mics, ports = self._shape
        require(speed.shape == (ports,), "one speed per port")
        for mic, port, delay, taps in self._paths:
            values = speed[port] * taps
            for sample, pa in enumerate(values, self._sample + delay):
                frame = self._pending.setdefault(sample, np.zeros(mics))
                frame[mic] += pa
        result = self._pending.pop(self._sample, np.zeros(mics))
        self._sample += 1
        return result
