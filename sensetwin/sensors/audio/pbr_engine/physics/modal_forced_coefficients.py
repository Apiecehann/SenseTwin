"""Pure CPU coefficients for exact forced zero-order-hold modal steps."""
from __future__ import annotations

import cmath
import math

import numpy as np

_PI = 3.14159265358979323846
_LN1000 = math.log(1000.0)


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


def _complex_expm1(value):
    if abs(value) >= 1.0e-5:
        return cmath.exp(value) - 1.0
    s2 = value * value / 2.0
    s3 = s2 * value / 3.0
    s4 = s3 * value / 4.0
    return value + s2 + s3 + s4


def _near_critical(omega2, gamma2):
    return abs(gamma2 - omega2) <= 64.0 * np.finfo(np.float64).eps * omega2


def _critical(omega, gamma, dt):
    decay = math.exp(-gamma * dt)
    a = decay * (1.0 + gamma * dt)
    b = decay * dt
    d = decay * (1.0 - gamma * dt)
    a_minus_one = math.expm1(-gamma * dt) + gamma * dt * decay
    return a, b, d, a_minus_one


def _underdamped(omega, gamma, delta, dt):
    angle = delta * dt
    decay = math.exp(-gamma * dt)
    b = decay * math.sin(angle) / delta
    a = decay * math.cos(angle) + gamma * b
    d = a - 2.0 * gamma * b
    scaled = complex(-gamma * dt, angle)
    a_minus_one = _complex_expm1(scaled).real + gamma * b
    return a, b, d, a_minus_one


def _overdamped(omega, gamma, delta, dt):
    plus = math.exp((-gamma + delta) * dt)
    minus = plus * math.exp(-2.0 * delta * dt)
    b = plus * (-math.expm1(-2.0 * delta * dt)) / (2.0 * delta)
    mean = 0.5 * (plus + minus)
    a = mean + gamma * b
    d = mean - gamma * b
    a_minus_one = 0.5 * (
        math.expm1((-gamma + delta) * dt)
        + math.expm1((-gamma - delta) * dt)) + gamma * b
    return a, b, d, a_minus_one


def _zoh(omega, gamma, dt):
    omega2 = omega * omega
    discriminant = gamma * gamma - omega2
    if _near_critical(omega2, gamma * gamma):
        return _critical(omega, gamma, dt)
    if discriminant < 0.0:
        return _underdamped(omega, gamma, math.sqrt(-discriminant), dt)
    return _overdamped(omega, gamma, math.sqrt(discriminant), dt)


def forced_coefficients(modes, sample_rate):
    """Return FP64 ``[M, 8]`` forced-ZOH coefficients for modal ``[M, 4]``.

    Columns are ``[a00, a01, a10, a11, input_q, input_v, omega, gamma]``.
    Input rows contain frequency in Hz, RT60 in seconds, mass, and real
    gain. Mass and gain are validated but do not enter the displacement /
    velocity ZOH coefficients; no speed coefficients are produced. Native
    remains the production authority; this CPU path is a reference accelerator.
    """
    values = _validate(modes, sample_rate)
    result = np.empty((len(values), 8), dtype=np.float64)
    dt = 1.0 / sample_rate
    for index, (hz, rt60, mass, _) in enumerate(values):
        omega, gamma, omega2, _resistance = _derived_values(
            float(hz), float(rt60), float(mass))
        a, b, d, a_minus_one = _zoh(omega, gamma, dt)
        result[index] = (a, b, -omega2 * b, d,
                         -a_minus_one / omega2, b, omega, gamma)
    _require(np.isfinite(result).all(), "forced coefficients must be finite")
    return result


def _derived_values(hz, rt60, mass):
    omega = 2.0 * _PI * hz
    gamma = _LN1000 / rt60
    omega2 = omega * omega
    resistance = 2.0 * mass * gamma
    _require(all(math.isfinite(value) for value in
                 (omega, gamma, omega2, resistance)),
             "derived modal values must be finite")
    return omega, gamma, omega2, resistance
