"""Independent scalar retarded-time reference used by physics tests."""
from __future__ import annotations

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, RHO_AIR


def clamped_position(track, times, sample_rate):
    """Sample an endpoint-clamped track without production code."""
    values = np.asarray(times, dtype=float)
    samples = values * sample_rate
    return np.stack([
        np.interp(
            samples, np.arange(len(track)), np.asarray(track)[:, axis])
        for axis in range(3)
    ], axis=-1)


def bisection_distance(source_at, receiver_at, time, source_speed_bound):
    """Solve R=||xs(t-R/c)-xr(t)|| by independent scalar bracketing."""
    current = np.linalg.norm(source_at(time) - receiver_at(time))
    ratio = source_speed_bound / C_AIR
    if ratio >= 1.0:
        raise ValueError("reference source motion must be subsonic")
    low, high = current / (1.0 + ratio), current / (1.0 - ratio)

    def residual(distance):
        emission = time - distance / C_AIR
        actual = np.linalg.norm(source_at(emission) - receiver_at(time))
        return distance - actual

    _check_bracket(residual, low, high, current)
    return _bisect(residual, low, high)


def _check_bracket(residual, low, high, current):
    tolerance = 1.0e-12 * max(1.0, current)
    if residual(low) > tolerance or residual(high) < -tolerance:
        raise AssertionError("reference root is not bracketed")


def _bisect(residual, low, high):
    for _ in range(80):
        middle = 0.5 * (low + high)
        if residual(middle) > 0.0:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)


def linear_sample(values, positions):
    """Independent zero-outside linear interpolation at sample coordinates."""
    positions = np.asarray(positions)
    base = np.floor(positions).astype(int)
    fraction = positions - base
    valid = (positions >= 0.0) & (positions <= len(values) - 1)
    safe = np.clip(base, 0, len(values) - 2)
    sampled = (1.0 - fraction) * values[safe] + fraction * values[safe + 1]
    return np.where(valid, sampled, 0.0)


def rising_crossings(signal):
    """Independent fractional rising-zero crossings away from clip edges."""
    crossings = np.flatnonzero((signal[:-1] <= 0.0) & (signal[1:] > 0.0))
    crossings = crossings[(crossings > 200) & (crossings < len(signal) - 100)]
    left = signal[crossings]
    fraction = -left / (signal[crossings + 1] - left)
    return crossings + fraction


def point_gain(point, frequency, distance):
    """The independent free-field complex pressure of one point mode."""
    phase = -2j * np.pi * frequency * distance / C_AIR
    return 0.5 * RHO_AIR * frequency * np.exp(phase) / distance
