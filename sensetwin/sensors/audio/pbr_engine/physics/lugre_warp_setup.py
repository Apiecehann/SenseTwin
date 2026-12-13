"""SDT guide/body resonator and radiation-filter coefficient initialization."""
from __future__ import annotations

import warp as wp

from .lugre_warp_resonators import clip

_PI = wp.constant(wp.float64(3.141592653589793))
_TWO_PI = wp.constant(wp.float64(6.283185307179586))


@wp.func
def mode_coefficients(modes: wp.array(dtype=wp.float64, ndim=2),
                      coefficients: wp.array(dtype=wp.float64, ndim=2),
                      mode: wp.int32, sample_rate: wp.float64,
                      dt: wp.float64):
    hz = clip(modes[mode, 0], wp.float64(30.0),
              wp.float64(0.44) * sample_rate)
    mass = wp.max(modes[mode, 2], wp.float64(5.0e-4))
    rt60 = wp.max(modes[mode, 1], wp.float64(2.0e-4))
    decay = wp.float64(2.0) * rt60 / wp.log(wp.float64(1000.0))
    gain = wp.max(modes[mode, 3], wp.float64(1.0e-9))
    omega = _TWO_PI * hz
    wt = omega * dt
    damping = wp.float64(2.0) / decay
    radius = wp.exp(-damping * dt)
    cosine = wp.cos(wt)
    sinc = wp.sin(wt) / wt
    tsinc = sinc * dt
    row = mode + 1
    coefficients[row, 0] = mass
    coefficients[row, 1] = omega * omega * mass
    coefficients[row, 2] = radius * sinc * dt * dt / mass
    coefficients[row, 3] = -wp.float64(2.0) * radius * cosine
    coefficients[row, 4] = radius * radius
    coefficients[row, 5] = cosine / tsinc - damping
    coefficients[row, 6] = -radius / tsinc
    coefficients[row, 7] = gain


@wp.func
def initialize_coefficients(
    modes: wp.array(dtype=wp.float64, ndim=2),
    coefficients: wp.array(dtype=wp.float64, ndim=2),
    params: wp.array(dtype=wp.float64, ndim=1),
):
    dt = wp.float64(1.0) / params[0]
    coefficients[0, 0] = wp.float64(1.0)
    coefficients[0, 1] = wp.float64(0.0)
    coefficients[0, 2] = dt * dt
    coefficients[0, 3] = -wp.float64(2.0)
    coefficients[0, 4] = wp.float64(1.0)
    coefficients[0, 5] = wp.float64(1.0) / dt
    coefficients[0, 6] = -wp.float64(1.0) / dt
    coefficients[0, 7] = wp.float64(1.0)
    high = wp.float64(0.42) * params[0]
    low = wp.min(wp.float64(45.0), high * wp.float64(0.5))
    cutoff = clip(wp.float64(185.0), low, high)
    g = wp.tan(_PI * cutoff / params[0])
    k = wp.float64(1.0) / wp.float64(0.707)
    a1 = wp.float64(1.0) / (wp.float64(1.0) + g * (g + k))
    a2 = g * a1
    coefficients[0, 8] = a1
    coefficients[0, 9] = a2
    coefficients[0, 10] = g * a2
    for mode in range(modes.shape[0]):
        mode_coefficients(modes, coefficients, mode, params[0], dt)
