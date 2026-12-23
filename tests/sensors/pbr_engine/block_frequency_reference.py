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


def _radial_bend(dims, speed):
    """First radial bend with tangential deflection and rotary inertia."""
    wave = 4.73004074486 / dims[1]
    gyration = dims[2] / math.sqrt(12.)
    shear = .011 * (5 / 6)
    compliance = 1 / .092 + (wave*gyration)**2 * (1 / .092 + 1 / shear)
    return speed * wave**2 * gyration / (2 * math.pi * math.sqrt(compliance))


def supported_torsion(lifted):
    """Rayleigh approximation with each block's two lowest families."""
    from spatial_action_fixtures import (
        A_DIMS_M, B_DIMS_M, GRIP_NORMAL_N, RADIUS_M, TOTAL_WEIGHT_N,
        expected_contact_loads,
    )

    wood = resolve_si_material("hardwood")
    modulus = wood.contact_modulus_pa / (1 - wood.poisson**2)

    def tangent(load, faces):
        # Equal radii and elastic compliances combine in series.
        return (6 * load * RADIUS_M * modulus**2)**(1/3) / faces

    link = sum(tangent(load, 2) for load in expected_contact_loads())
    ground = tangent(TOTAL_WEIGHT_N, 1)
    if lifted:
        ground = 2 * tangent(GRIP_NORMAL_N, 1)
    dims = (A_DIMS_M, B_DIMS_M)
    masses = wood.density_kg_m3 * np.prod(dims, axis=1) / 2
    free = [(torsion_frequency(d[0]), _radial_bend(d, wood.wave_speed_m_s))
            for d in dims]
    stiffness = np.diag((2 * np.pi * np.ravel(free))**2)
    points = np.repeat(np.diag(1 / np.sqrt(masses)), 2, axis=1)
    relative = points[0] - points[1]
    stiffness += link * np.outer(relative, relative)
    stiffness += ground * np.outer(points[1], points[1])
    return np.sqrt(np.linalg.eigvalsh(stiffness)[:2]) / (2 * np.pi)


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
