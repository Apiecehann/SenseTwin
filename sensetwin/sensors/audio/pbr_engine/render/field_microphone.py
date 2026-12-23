"""Read committed pressure and particle velocity on a uniform clock."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from ..core.constants import AIR_IMPEDANCE
from ..physics.exterior import real_array, require


@dataclass(frozen=True)
class Channel:
    name: str
    seed: int
    xyz: tuple
    times: tuple = (0.,)
    facing: tuple = (1., 0., 0.)
    omni: float = 1.
    response: tuple = (1.,)
    noise_pa: float = 0.
    windows: tuple | None = None

    def __post_init__(self):
        require(isinstance(self.name, str) and self.name.strip(),
                "missing channel name")
        require(type(self.seed) is int and self.seed >= 0, "invalid seed")
        _path(self.times, self.xyz)
        _device(self)
        _windows(self.windows)


def _path(times, xyz):
    t = real_array(times)
    require(t.ndim == 1 and t.size, "missing trajectory times")
    require(np.all(np.diff(t) > 0), "unordered trajectory")
    require(np.atleast_2d(real_array(xyz)).shape == (len(t), 3),
            "expected world positions for trajectory")


def _device(channel):
    axis = real_array(channel.facing)
    require(axis.shape == (3,), "expected facing vector")
    require(abs(np.linalg.norm(axis) - 1) < 1e-9, "unit facing required")
    require(0 <= channel.omni <= 1, "invalid omni fraction")
    require(0 <= channel.noise_pa < np.inf, "invalid noise")
    response = real_array(channel.response)
    require(response.ndim == 1 and response.size, "invalid FIR response")


def _windows(windows):
    if windows is None:
        return
    for window in windows:
        span = real_array(window)
        require(span.shape == (2,), "expected time pair")
        require(span[0] < span[1], "empty observation window")


def _position(channel, time):
    xyz = np.atleast_2d(channel.xyz)
    if len(xyz) == 1:
        return xyz[0]
    return [np.interp(time, channel.times, axis) for axis in xyz.T]


def _active(channel, time):
    if channel.windows is None:
        return np.ones(time.shape, bool)
    active = np.zeros(time.shape, bool)
    for start, end in channel.windows:
        active |= (start <= time) & (time < end)
    return active


def _deliver(channel, pressure, source, rate, time):
    converted = resample_poly(pressure, rate, source, window=("kaiser", 9.))
    n = len(time)
    require(len(converted) >= n, "insufficient pressure history")
    filtered = np.convolve(converted, channel.response)[:n]
    rng = np.random.Generator(np.random.PCG64(channel.seed))
    filtered += rng.normal(scale=channel.noise_pa, size=n)
    require(np.isfinite(filtered).all(), "nonfinite device output")
    active = _active(channel, time)
    return np.where(active, filtered, 0.), active


class Microphones:
    """Observe simultaneous channels without retaining the field."""

    def __init__(self, channels, rate, source):
        require(type(rate) is int and rate > 0, "invalid output clock")
        require(rate <= source, "solve again at a higher validated rate")
        self.rate = rate
        self.source = source
        self.channels = tuple(channels)
        require(self.channels, "missing microphones")
        names = {c.name for c in self.channels}
        require(len(names) == len(self.channels), "duplicate channel")
        self.facing = np.array([c.facing for c in self.channels])
        self.omni = np.array([c.omni for c in self.channels])

    def read(self, time, observe):
        xyz = np.array([_position(c, time) for c in self.channels])
        p, u = map(real_array, observe(xyz))
        require(p.shape == self.omni.shape, "expected pressure per channel")
        require(u.shape == xyz.shape, "expected velocity per channel")
        axial = np.sum(self.facing * u, axis=1)
        return self.omni * p - (1 - self.omni) * AIR_IMPEDANCE * axial

    def finish(self, values, count):
        """Filter across all joins, including disabled observation windows."""
        time = np.arange(count) / self.rate
        columns = zip(self.channels, values.T, strict=True)
        signals, masks = zip(*(
            _deliver(c, p, self.source, self.rate, time) for c, p in columns
        ))
        return np.column_stack(signals), np.column_stack(masks)
