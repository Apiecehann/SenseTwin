"""Independent center-tap audibility and window-specific modal dominance.

The reference assembles the rail matrices and Rayleigh aperture without the
production graph compiler. The authored contact parameters drive a separately
integrated Hunt-Crossley pulse, then each independent mass-normalized mode is
stepped through its own damped pole and complex radiation readout.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh
from scipy.signal import lfilter

from sensetwin.sensors.audio.pbr_engine.core.constants import AUDIO_BAND_HZ

WINDOWS = {"attack": (0., .008), "body": (.008, .04),
           "tail": (.04, .12)}
TAP_POINT = np.array([[-.0002, 0., 0.]])
SAMPLE_RATE = 48000.
SAMPLE_COUNT = 24000
OVERSAMPLE = 16
INTEGRATION_POINTS = 160


class TapContact(NamedTuple):
    """Authored contact-law inputs for the measured center tap."""

    mass_kg: float
    velocity_m_s: float
    k_hertz: float
    diss_hc: float


def _boundary_area(plate):
    nodes, weights = np.polynomial.legendre.leggauss(32)
    axis = .5*(nodes+1.)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    dims = plate.dims
    points = np.column_stack((((u-.5)*dims[0]).ravel(),
                              ((v-.5)*dims[1]).ravel(),
                              np.zeros(u.size)))
    area_weights = np.outer(weights/2, weights/2).ravel()
    return np.average(plate.boundary.maps(points), axis=0,
                      weights=area_weights)


def _area_coordinates(plate):
    rigid = [1/math.sqrt(plate.mass), 0., 0.] if plate.rigid else []
    bending = [4/(math.pi**2*m*n)/math.sqrt(plate.mass/4)
               for m, n in plate.rows()]
    edge = _boundary_area(plate) if plate.boundary is not None else []
    return np.r_[rigid, bending, edge]


def _tap_projections(built, vectors):
    area = sum(_area_coordinates(plate) @ vectors[built.block(index), :]
               for index, plate in enumerate(built.plates))
    center = built.plates[0].coordinate_map(TAP_POINT)[0]
    pickup = center @ vectors[built.block(0), :]
    return area, pickup


@lru_cache(maxsize=8)
def _tap_state(spacing):
    """Independent modal frequencies, complex drive, loss and audibility."""
    from rail_aperture_reference import coherent_gain, radiation_gamma
    from rail_damping_reference import structural_gamma
    from rail_reference import rail_assembly

    built, stiffness, mass = rail_assembly(spacing)
    values, vectors = eigh(stiffness, mass)
    hz = np.sqrt(values)/(2*math.pi)
    area, pickup = _tap_projections(built, vectors)
    gain = coherent_gain(built, vectors, hz)
    gamma = structural_gamma(built, vectors)
    gamma += radiation_gamma(built, vectors, hz)
    audible = np.abs(pickup*area) > 1.e-12
    return hz, pickup*gain, gamma, audible


def _contact_step(contact, penetration, velocity, dt, substeps):
    """Advance one fine-rate frame of the unilateral contact."""
    total = 0.0
    for _ in range(substeps):
        penetration += dt*velocity
        if penetration <= 0.0:
            break
        force = (contact.k_hertz*penetration**1.5
                 * max(0.0, 1.0+contact.diss_hc*velocity))
        velocity -= dt*force/contact.mass_kg
        total += force
    return penetration, velocity, total/substeps


def _contact_trace(contact):
    """Integrate the contact until release at the fine sampling rate."""
    rate = SAMPLE_RATE*OVERSAMPLE
    duration = 2.87*(contact.mass_kg**2
                     / (.5625*contact.k_hertz**2
                        * contact.velocity_m_s))**.2
    substeps = max(1, math.ceil(
        INTEGRATION_POINTS/(rate*duration)))
    dt = 1.0/(rate*substeps)
    penetration = 0.0
    velocity = contact.velocity_m_s
    trace = []
    while len(trace) < SAMPLE_COUNT*OVERSAMPLE:
        penetration, velocity, frame = _contact_step(
            contact, penetration, velocity, dt, substeps)
        if penetration <= 0.0:
            break
        trace.append(frame)
    return trace


def _decimate(trace):
    values = np.pad(trace, (0, (-len(trace)) % OVERSAMPLE))
    return values.reshape(-1, OVERSAMPLE).mean(axis=1)


def _contact_pulse(contact: TapContact) -> np.ndarray:
    """Integrate and decimate one Hunt-Crossley pulse independently."""
    return _decimate(_contact_trace(contact))


def _mode_pressures(spacing, contact):
    hz, drive, gamma, audible = _tap_state(spacing)
    pulse = _contact_pulse(contact)
    count = max(SAMPLE_COUNT, len(pulse)+1)
    source = np.zeros(count)
    source[:len(pulse)] = pulse/SAMPLE_RATE
    pressures = np.zeros((len(hz), count))
    for index, (frequency, gain, decay) in enumerate(
            zip(hz, drive, gamma)):
        omega = 2.0*math.pi*frequency
        radius = math.exp(-decay/SAMPLE_RATE)
        pole = radius*np.exp(1j*omega/SAMPLE_RATE)
        state = lfilter([1.0], [1.0, -pole], source)
        ratio = decay/omega
        velocity = state.real-ratio*state.imag
        acceleration = (-2.0*ratio*state.real
                        - (1.0-ratio**2)*state.imag)
        pressures[index] = gain.real*velocity+gain.imag*acceleration
    return hz, pressures, audible


def _window_prediction(hz, pressures, audible, start, stop):
    first, last = round(start*SAMPLE_RATE), round(stop*SAMPLE_RATE)
    energy = np.sum(pressures[:, first:last]**2, axis=1)
    outside = (hz < 20.0) | (hz > AUDIO_BAND_HZ)
    energy[outside | ~audible] = 0.0
    index = int(np.argmax(energy))
    near = np.abs(hz-hz[index]) <= 240.0
    retention = 100.0*energy[near].sum()/energy.sum()
    return {"frequency_hz": float(hz[index]),
            "max_240hz_pct": float(retention)}


@lru_cache(maxsize=16)
def dominant_tap_windows(spacing, contact: TapContact):
    """Predict frequency and retention in each canonical PCM window."""
    hz, pressures, audible = _mode_pressures(spacing, contact)
    return {
        name: _window_prediction(hz, pressures, audible, start, stop)
        for name, (start, stop) in WINDOWS.items()
    }


@lru_cache(maxsize=16)
def dominant_tap_settling_ms(spacing, contact: TapContact):
    """Predict -30 dB settling from the coherent multimodal free decay."""
    from scripts.measure_single_tap import measure

    hz, pressures, audible = _mode_pressures(spacing, contact)
    band = (hz >= 20.0) & (hz <= AUDIO_BAND_HZ) & audible
    pressure = pressures[band].sum(axis=0)
    return measure(pressure.astype(np.float32), SAMPLE_RATE, 0.)["t30_ms"]


@lru_cache(maxsize=16)
def dominant_tap_modes(spacing, contact: TapContact):
    """Return only the dominant frequency predicted for each PCM window."""
    windows = dominant_tap_windows(spacing, contact)
    return {name: row["frequency_hz"] for name, row in windows.items()}
