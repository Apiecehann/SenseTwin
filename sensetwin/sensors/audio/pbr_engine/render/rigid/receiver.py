"""Continuous pressure integration for the rigid fallback receiver."""
import numpy as np

from ...core.constants import SR
from ...core.filters import lfilter

DELAY = 48


def forced_latency(banks):
    """Match the native forced bank's continuous receiver selection."""
    for bank in banks:
        if np.any(np.asarray(bank.frequency_hz) >= SR / 2):
            return DELAY
    return 0


def latency(*banks):
    """Direct-only paths have no filtered mode to align."""
    active = any(len(getattr(bank, "frequency_hz", ())) for bank in banks)
    return DELAY if active else 0


def _taps(exponent):
    """Blackman-windowed Dirichlet kernel integrated per interval."""
    span = 2 * DELAY
    k = np.arange(-44, 45)
    # Fourier coefficients of a centered Blackman window.
    weights = np.convolve(np.ones(85), [.04, .25, .42, .25, .04])
    z = exponent - 2j * np.pi * k / span
    terms = np.zeros(span, complex)
    terms[k] = weights * np.expm1(z) / z
    response = np.fft.ifft(terms)
    return np.r_[0., np.roll(response, DELAY - 1)]


def pressure(hz, rt, pulse, gain, size):
    """Observe analytic ringdown from a sequence of velocity kicks."""
    omega = 2 * np.pi * hz
    gamma = np.log(1000.) / rt
    exponent = (-gamma + 1j * omega) / SR
    pole = np.exp(exponent)
    drive = np.zeros(size)
    count = min(size, len(pulse))
    drive[:count] = pulse[:count]
    state = lfilter([1.], [1., -pole], drive)
    velocity = (1. + 1j * gamma / omega) * state
    accel = (-gamma / omega + 1j) * velocity
    opening = gain.real * velocity + gain.imag * accel
    return lfilter(_taps(exponent), [1.], opening).real


def add_held(audio, plan, pulses, sr):
    """Preserve the full loaded solve and align its sampled output."""
    from ...physics.loaded.receiver import held_receiver

    pressure = np.zeros_like(audio)
    held_receiver(pressure, plan, pulses, sr)
    audio[DELAY:] += pressure[:-DELAY]
