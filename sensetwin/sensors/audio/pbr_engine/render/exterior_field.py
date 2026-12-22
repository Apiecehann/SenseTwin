"""Causal fixed receiver pressure for calibrated exterior port speeds."""

import numpy as np

from ..core.constants import C_AIR, SR
from ..core.numeric import numeric
from ..physics.exterior import Exterior, frequencies, real_array, require


def _fit(hz, transfer, delay, tolerance):
    inputs = np.r_[hz, transfer.real, transfer.imag]
    result = numeric(958, [SR, delay, tolerance], inputs, 6)
    require(result[0], "inaccurate pressure transfer fit")
    return result[1:]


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
        return self._window(speed[None])[0]

    def _window(self, speed):
        mics, ports = self._shape
        count = len(speed)
        require(speed.shape == (count, ports), "one speed per port")
        delays = [self._sample + path[2] for path in self._paths]
        # Compact sparse delay ranges without filling long silent gaps.
        samples = set(self._pending)
        samples.update(range(self._sample, self._sample + count))
        for start in set(delays):
            samples.update(range(start, start + count + 4))
        index = {s: i for i, s in enumerate(sorted(samples))}
        paths = [[index[start], *path[3]]
                 for start, path in zip(delays, self._paths)]
        history = np.zeros((len(index), mics))
        for sample, value in self._pending.items():
            history[index[sample]] = value
        inputs = np.r_[np.ravel(paths), speed.ravel(), history.ravel()]
        rows = numeric(959, [mics, ports, count], inputs, history.size)
        rows = rows.reshape(history.shape)
        self._pending = {s: rows[i].copy() for s, i in index.items()
                         if i >= count}
        self._sample += count
        return rows[:count].copy()
