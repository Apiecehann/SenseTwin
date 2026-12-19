"""Fixed exterior ports. Harmonic force is the load seen by the driver."""
from dataclasses import dataclass

import numpy as np
from scipy.special import j1, struve

from ..core.constants import AIR_IMPEDANCE, AUDIO_BAND_HZ, C_AIR


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def real_array(data):
    require(np.isrealobj(data), "expected real data")
    value = np.array(data, dtype=float)
    require(np.isfinite(value).all(), "nonfinite input")
    return value


def frequencies(hz):
    f = real_array(hz)
    require(f.ndim == 1 and f.size, "frequency vector required")
    require(np.all((0 < f) & (f <= AUDIO_BAND_HZ)), "unsupported band")
    require(np.all(np.diff(f) > 0), "expected ascending frequencies")
    return f


@dataclass(frozen=True)
class Exterior:
    """Frequency by output by port, SI peak phasors."""

    hz: np.ndarray
    area_m2: np.ndarray
    force_impedance: np.ndarray
    pressure_transfer: np.ndarray

    def power_w(self, speed):
        v = np.asarray(speed, complex)
        require(v.shape == self.area_m2.shape, "one speed per port")
        require(np.isfinite(v).all(), "nonfinite speed")
        return (v.conj() @ self.force_impedance @ v).real / 2


def piston(hz, radius_m, axial_distance_m):
    """Exact baffled disk driving impedance and on-axis field."""
    f = frequencies(hz)
    radius = float(radius_m)
    require(0 < radius < np.inf, "invalid piston radius")
    d = real_array(axial_distance_m)
    require(d.ndim == 1 and (d > 0).all(), "invalid axial distances")
    k = 2 * np.pi * f / C_AIR
    ka = k * radius
    require(ka.max() < 1e4, "unresolved piston")
    r = 1 - j1(2 * ka) / ka
    small = ka < 1e-3
    x = ka[small] ** 2
    r[small] = x / 2 - x**2 / 12
    area = np.array([np.pi * radius**2])
    z = AIR_IMPEDANCE * area * (r + 1j * struve(1, 2 * ka) / ka)
    delta = radius**2 / (np.hypot(d, radius) + d)
    phase = -1j * k[:, None]
    h = -AIR_IMPEDANCE * np.exp(phase * d) * np.expm1(phase * delta)
    return Exterior(f, area, z[:, None, None], h[:, :, None])
