"""Positive-real matrix fit and midpoint radiation reaction."""
from dataclasses import dataclass

import numpy as np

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


def _response(s, omega, damping):
    return s / (s**2 + s * damping + omega**2)


def _poles(hz):
    low, high = 2 * np.pi * hz[[0, -1]]
    count = int(32 + 12 * np.log(high / low))
    w = np.geomspace(low / 2, 256 * high, count)
    return np.tile(w, 2), np.concatenate((0.35 * w, 2 * w))


def _positive(matrix):
    eig, axes = np.linalg.eigh(matrix)
    scaled = axes * np.maximum(eig, 0)[:, None, :]
    return scaled @ axes.transpose(0, 2, 1)


def _coefficients(kernel, z):
    # Normalise columns before accelerated projected gradient descent.
    kernel = np.vstack((kernel.real, kernel.imag * 0.1))
    z = np.concatenate((z.real, z.imag * 0.1))
    norm = np.linalg.norm(kernel, axis=0)
    a = kernel / norm
    scale = np.linalg.norm(a, ord=2)**2
    adj = a.conj().T / scale
    shape = (a.shape[1], *z.shape[1:])
    coeff = y = np.zeros(shape)
    for i in range(1800):
        err = a @ y.reshape(len(y), -1) - z.reshape(len(z), -1)
        grad = (adj @ err).real.reshape(shape)
        updated = _positive(y - grad)
        y = updated + i / (i + 3) * (updated - coeff)
        coeff = updated
    return coeff / norm[:, None, None]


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
        h = _response(2j * np.pi * data.hz[:, None], self._w, self._d)
        z = data.force_impedance
        self._b = _coefficients(h, z)
        self.error = _error(z, self.impedance(data.hz))
        require(self.error <= tolerance, "inaccurate radiation fit")
        self._x = np.zeros(self._b.shape[:2])
        self._v = np.zeros_like(self._x)
        self.radiated_j = 0.0

    def impedance(self, hz):
        f = frequencies(hz)
        lo, hi = self.band_hz
        require(lo <= f.min() and f.max() <= hi, "outside fit band")
        h = _response(2j * np.pi * f[:, None], self._w, self._d)
        return np.einsum("fk,kij->fij", h, self._b)

    def _quadratic(self, value):
        return np.einsum("ki,kij,kj->k", value, self._b, value)

    @property
    def stored_j(self):
        potential = self._w**2 @ self._quadratic(self._x)
        return float((potential + self._quadratic(self._v).sum()) / 2)

    def _midpoint(self, dt_s):
        require(0 < dt_s * self.band_hz[1] <= 0.05,
                "need at least twenty steps per shortest fitted cycle")
        half = dt_s / 2
        k = self._w**2
        denom = 1 + half * (self._d + half * k)
        free = self._v - half * k[:, None] * self._x
        return free / denom[:, None], half / denom

    def reaction(self, dt_s):
        """Return offset force and velocity Jacobian without advancing."""
        free, slope = self._midpoint(dt_s)
        offset = np.einsum("kij,kj->i", self._b, free)
        return offset, np.einsum("k,kij->ij", slope, self._b)

    def advance(self, outward_m_s, dt_s):
        """Return signed mean port pressure opposing outward motion."""
        u = real_array(outward_m_s)
        require(u.shape == self.area_m2.shape, "one speed per port")
        free, slope = self._midpoint(dt_s)
        mid = free + slope[:, None] * u
        self._x += dt_s * mid
        self._v = 2 * mid - self._v
        self.radiated_j += dt_s * (self._d @ self._quadratic(mid))
        force = np.einsum("kij,kj->i", self._b, mid)
        return force / self.area_m2
