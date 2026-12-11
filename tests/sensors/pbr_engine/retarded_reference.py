"""Independent scalar retarded-time reference used by physics tests."""
from __future__ import annotations

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, RHO_AIR


def clamped_position(track, times, sample_rate):
    """Sample a position track with endpoint clamping, without production code."""
    values = np.asarray(times, dtype=float)
    samples = values * sample_rate
    return np.stack([
        np.interp(samples, np.arange(len(track)), np.asarray(track)[:, axis])
        for axis in range(3)
    ], axis=-1)


def bisection_distance(source_at, receiver_at, time, speed_bound):
    """Solve the distance residual by scalar bracketing and 80 bisections."""
    current = np.linalg.norm(source_at(time) - receiver_at(time))
    ratio = speed_bound / C_AIR
    if ratio >= 1.0:
        raise ValueError("reference motion must be subsonic")
    low, high = current / (1.0 + ratio), current / (1.0 - ratio)

    def residual(distance):
        emission = time - distance / C_AIR
        actual = np.linalg.norm(source_at(emission) - receiver_at(emission))
        return distance - actual

    tolerance = 1.0e-12 * max(1.0, current)
    if residual(low) > tolerance or residual(high) < -tolerance:
        raise AssertionError("reference root is not bracketed")
    for _ in range(80):
        middle = 0.5 * (low + high)
        if residual(middle) > 0.0:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)


def point_gain(point, frequency, distance):
    """The independent free-field complex pressure of one point mode."""
    phase = -2j * np.pi * frequency * distance / C_AIR
    return 0.5 * RHO_AIR * frequency * np.exp(phase) / distance
