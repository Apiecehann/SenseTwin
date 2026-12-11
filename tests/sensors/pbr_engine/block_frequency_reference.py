"""Independent torsion-frequency oracle for spatial-action acceptance.

The free-free timber torsion family follows directly from authored dimensions
and measured wood moduli, without the production compiler or modal assembler.
"""
from __future__ import annotations

import math

import numpy as np

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)


def torsion_frequency(length_m):
    """Return the lowest free-free torsion frequency about the L axis."""
    material = resolve_si_material("hardwood")
    return material.wave_speed_m_s*math.sqrt(0.011)/(2*length_m)


def spectral_peak_frequencies(pcm, sample_rate):
    """Locate prominent spectral peaks without using a compiled mode bank."""
    from scipy.signal import find_peaks

    signal = np.asarray(pcm, dtype=float)
    signal = signal-np.mean(signal)
    spectrum = np.abs(np.fft.rfft(signal*np.hanning(signal.size),
                                  n=8*signal.size))
    peaks, _ = find_peaks(spectrum, prominence=0.01*spectrum.max())
    frequencies = np.fft.rfftfreq(8*signal.size, 1.0/sample_rate)
    return frequencies[peaks]
