"""Native coefficients for exact forced zero-order-hold modal steps."""
from __future__ import annotations

import math

import numpy as np

def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _validate(modes, sample_rate):
    values = np.asarray(modes, dtype=np.float64)
    _require(values.ndim == 2 and values.shape[1] == 4,
             "modes must have shape (M, 4)")
    _require(np.isfinite(values).all(), "modes must be finite")
    _validate_rate(sample_rate)
    _validate_domain(values, sample_rate)
    return values


def _validate_rate(sample_rate):
    _require(math.isfinite(sample_rate) and 0.0 < sample_rate <= 1.0e7,
             "sample_rate must be finite and in (0, 1e7]")


def _validate_domain(values, sample_rate):
    _require((values[:, 0] > 0.0).all(), "frequencies must be positive")
    _require((values[:, 0] < 0.5 * sample_rate).all(),
             "frequencies must be below Nyquist")
    _require((values[:, 1:3] > 0.0).all(),
             "rt60 and mass must be positive")


def _zoh(omega, gamma, dt):
    from ..core.numeric import numeric

    return numeric(709, [omega, gamma, dt], (), 4)


def _packed_coefficients(values, sample_rate):
    from ..core.numeric import numeric

    try:
        return numeric(702, [sample_rate], values, len(values) * 8)
    except ValueError as error:
        raise ValueError("derived modal values must be finite") from error


def forced_coefficients(modes, sample_rate):
    """Pack the native ZOH matrix, input gains and rates for each mode."""
    values = _validate(modes, sample_rate)
    if not len(values):
        return np.empty((0, 8), dtype=np.float64)
    result = _packed_coefficients(values, sample_rate)
    _require(np.isfinite(result).all(), "forced coefficients must be finite")
    return result.reshape(-1, 8)
