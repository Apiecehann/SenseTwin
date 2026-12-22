"""Positive-real matrix fit and midpoint radiation reaction."""
from dataclasses import dataclass

import numpy as np

from ..core.numeric import numeric
from .exterior import Exterior, frequencies, real_array, require


@dataclass(frozen=True)
class LossSource:
    """Driver declaration, one traceable reference per port."""

    kind: str
    reference: str
    includes_exterior: bool

    def check(self):
        require(self.kind in ("structural", "lossless", "internal"),
                "unseparated damping")
        require(isinstance(self.reference, str) and self.reference.strip(),
                "untraceable damping")
        require(self.includes_exterior is False, "duplicate exterior loss")


def _poles(hz):
    low, high = 2 * np.pi * hz[[0, -1]]
    count = int(32 + 12 * np.log(high / low))
    w = np.geomspace(low / 2, 256 * high, count)
    return np.tile(w, 2), np.concatenate((0.35 * w, 2 * w))


def _relative(target, error):
    norm = np.linalg.norm(target, axis=(1, 2))
    denom = np.maximum(norm, norm.max() * 1e-6)
    return np.max(np.linalg.norm(error, axis=(1, 2)) / denom)


def _error(z, result):
    diff = result - z
    return max(_relative(z, diff), _relative(z.real, diff.real))


def _check(data, sources):
    f = frequencies(data.hz)
    require(len(f) >= 4, "insufficient fit samples")
    n = len(data.area_m2)
    require(len(sources) == n, "loss provenance required per port")
    for source in sources:
        source.check()
    require(np.all(real_array(data.area_m2) > 0), "invalid port areas")
    z = data.force_impedance
    require(z.shape == (len(f), n, n), "invalid load shape")
    require(np.isfinite(z).all(), "invalid load")
    require(np.allclose(z, z.swapaxes(1, 2)), "nonreciprocal load")
    require(np.linalg.eigvalsh(z.real).min() >= 0, "active load")
    require(np.linalg.norm(z.real) > 0, "no outgoing power")


class ExteriorState:
    """Fit a port load. Interval work = stored energy change + export."""

    def __init__(self, data: Exterior, sources, *, tolerance=0.05):
        self.sources = tuple(sources)
        _check(data, self.sources)
        require(0 < tolerance <= 0.1, "invalid fit tolerance")
        self.area_m2 = data.area_m2.copy()
        self.band_hz = data.hz[[0, -1]].copy()
        self._w, self._d = _poles(data.hz)

        z = data.force_impedance
        k, n = len(self._w), len(self.area_m2)
        inputs = np.r_[data.hz, self._w, self._d, z.real.ravel(),
                       z.imag.ravel()]
        self._b = numeric(950, [len(z), k, n], inputs, k*n*n)
        self._b = self._b.reshape(k, n, n)
        self.error = _error(z, self.impedance(data.hz))
        require(self.error <= tolerance, "inaccurate radiation fit")
        self._x = np.zeros(self._b.shape[:2])
        self._v = np.zeros_like(self._x)
        self.radiated_j = 0.0

    def impedance(self, hz):
        f = frequencies(hz)
        lo, hi = self.band_hz
        require(lo <= f.min() and f.max() <= hi, "outside fit band")
        k, n = self._b.shape[:2]
        inputs = np.r_[f, self._w, self._d, self._b.ravel()]
        out = numeric(951, [len(f), k, n], inputs, 2*len(f)*n*n)
        real, imag = out.reshape(2, len(f), n, n)
        return real + 1j*imag

    def _pack(self):
        return np.r_[self._w, self._d, self.area_m2, self._b.ravel(),
                     self._x.ravel(), self._v.ravel(), self.radiated_j]

    def _publish(self, state):
        self._x, self._v = state[:-1].copy().reshape(2, *self._x.shape)
        self.radiated_j = float(state[-1])

    def _state(self, dt, speed):
        k, n = self._x.shape
        size = 2 + 2*n + n*n + 2*k*n
        return numeric(952, [k, n, dt], np.r_[self._pack(), speed], size)

    @property
    def stored_j(self):
        return float(self._state(0., np.zeros_like(self.area_m2))[0])

    def _check_step(self, dt_s):
        require(0 < dt_s * self.band_hz[1] <= 0.05,
                "need at least twenty steps per shortest fitted cycle")

    def reaction(self, dt_s):
        """Return offset force and velocity Jacobian without advancing."""
        self._check_step(dt_s)
        n = len(self.area_m2)
        out = self._state(dt_s, np.zeros(n))[1:]
        return out[:n], out[n:n+n*n].reshape(n, n)

    def advance(self, outward_m_s, dt_s):
        """Return signed mean port pressure opposing outward motion."""
        u = real_array(outward_m_s)
        require(u.shape == self.area_m2.shape, "one speed per port")
        self._check_step(dt_s)
        n = len(u)
        out = self._state(dt_s, u)[1+n+n*n:]
        self._publish(out[n:])
        return out[:n].copy()
