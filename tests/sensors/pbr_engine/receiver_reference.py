"""Independent oversampled quadrature of continuous modal pressure."""
from functools import lru_cache

import numpy as np
from scipy.signal import lfilter
from scipy.special import roots_legendre


@lru_cache(maxsize=8)
def _aperture(order):
    samples, weights = roots_legendre(order)
    time = (samples + 1.) / 2.
    lag = np.arange(1, 97)[:, None] - time - 48
    phase = 2 * np.pi * lag / 96
    window = .42 + .5 * np.cos(phase) + .08 * np.cos(2 * phase)
    sinc = (85 / 96) * np.sinc(85 * lag / 96) / np.sinc(lag / 96)
    return time, window * sinc * weights / 2.


def observe(state, hz, gamma, sr, real, imag, *, order=32):
    """Integrate pressure over each interval before downsampling."""
    exponent = (-gamma + 2j * np.pi * hz) / sr
    count = order + int(abs(exponent) / order) * order
    time, kernel = _aperture(count)
    poles = np.exp(exponent * time)
    taps = np.sum(kernel * poles, axis=1)
    q = gamma / (2 * np.pi * hz)
    opening = (1. + 1j * q) * (real + imag * (-q + 1j)) * state
    return lfilter(np.r_[0., taps], [1.], opening).real
