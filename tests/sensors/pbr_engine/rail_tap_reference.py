"""Independent center-tap audibility and window-specific modal dominance.

The reference assembles the rail matrices and Rayleigh aperture without the
production graph compiler. The measured force impulse, duration and peak drive
an independently integrated Tukey pulse, then each mass-normalized mode is
stepped through its own damped pole and complex radiation readout. Window
predictions use the summed modal pressure, never per-mode energy selection.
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


class TapContact(NamedTuple):
    """Measured force evidence for the captured center tap."""

    impulse_ns: float
    duration_s: float
    peak_force_n: float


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


def _coherent_gain(built, vectors, frequencies):
    """Project the aperture with the fixture's actual receiver pose."""
    from rail_aperture_reference import TABLE_RECEIVER, plate_gain

    gain = np.zeros(len(frequencies), dtype=complex)
    for index, frequency in enumerate(frequencies):
        parts = (
            plate_gain(built.plates[0], frequency, (0., -.1, 1.)),
            plate_gain(built.plates[1], frequency, (0., -.1, 1.)),
            plate_gain(built.plates[2], frequency, TABLE_RECEIVER, True),
        )
        gain[index] = sum(
            part @ vectors[built.block(owner), index]
            for owner, part in enumerate(parts))
    return gain


@lru_cache(maxsize=8)
def _tap_state(spacing):
    """Independent modal frequencies, complex drive, loss and audibility."""
    from rail_aperture_reference import C_AIR, RHO_AIR
    from rail_damping_reference import structural_gamma
    from rail_reference import rail_assembly

    built, stiffness, mass = rail_assembly(spacing)
    values, vectors = eigh(stiffness, mass)
    hz = np.sqrt(values)/(2*math.pi)
    area, pickup = _tap_projections(built, vectors)
    gain = _coherent_gain(built, vectors, hz)
    gamma = structural_gamma(built, vectors)
    gamma += 4*math.pi*abs(gain)**2/(2*RHO_AIR*C_AIR)
    audible = np.abs(pickup*area) > 1.e-12
    return hz, pickup*gain, gamma, audible


def _tukey_area(position, taper):
    """Integrate a unit-height symmetric Tukey window from zero."""
    u = min(1., max(0., float(position)))
    if taper <= 0.:
        return u
    half = taper/2
    if u < half:
        return .5*(u-half/math.pi*math.sin(math.pi*u/half))
    if u <= 1-half:
        return u-half/2
    tail = u-(1-half)
    phase = math.pi*(1-u)/half
    return 1-1.5*half+.5*(tail+half/math.pi*math.sin(phase))


def _contact_pulse(contact: TapContact) -> np.ndarray:
    """Integrate the measured Tukey pulse without production kernels."""
    if contact.impulse_ns <= 0. or contact.duration_s <= 0.:
        return np.zeros(0)
    span = contact.duration_s*SAMPLE_RATE
    edges = np.minimum(np.arange(math.ceil(span)+1)/span, 1.)
    mean = contact.impulse_ns/contact.duration_s
    taper = 1.
    if contact.peak_force_n < 2*mean:
        taper = min(1., max(0., 2*(1-mean/contact.peak_force_n)))
    area = np.array([_tukey_area(edge, taper) for edge in edges])
    return SAMPLE_RATE*contact.impulse_ns*np.diff(area)/area[-1]


def audio_band_window(segment, *, taper=False, sr=SAMPLE_RATE, low_hz=20.):
    """Measure a window with its spectral peak restricted to an audio band.

    Rectangular attack spectra can put their largest bin in non-modal DC or
    low-frequency leakage. The rail's lowest assembled mode is about 316 Hz,
    so attack windows use a 200 Hz--24 kHz modal band in both measurements.
    Power retention always keeps the canonical full-band definition.
    """
    from scripts.measure_single_tap import window_bands, window_signal

    measured = window_bands(segment, sr, taper=taper)
    signal = window_signal(segment, taper)
    if signal is None:
        return measured
    size = 1 << (len(signal)*8-1).bit_length()
    energy = abs(np.fft.rfft(signal, size))**2
    frequency = np.fft.rfftfreq(size, 1/sr)
    band = (frequency >= low_hz) & (frequency <= 24000.)
    energy[~band] = 0.
    measured["spectral_peak_hz"] = (
        float(frequency[energy.argmax()]) if energy.any() else None)
    return measured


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


def _window_prediction(hz, pressures, audible, start, stop, *, low_hz=20.):
    first, last = round(start*SAMPLE_RATE), round(stop*SAMPLE_RATE)
    outside = (hz < 20.0) | (hz > AUDIO_BAND_HZ)
    band = ~outside & audible
    if not np.any(band):
        return {"frequency_hz": None, "max_240hz_pct": None}
    pressure = pressures[band].sum(axis=0)
    measured = audio_band_window(
        pressure[first:last], sr=SAMPLE_RATE, low_hz=low_hz)
    return {"frequency_hz": measured["spectral_peak_hz"],
            "max_240hz_pct": measured["max_240hz_pct"]}


def _hann_prediction(pressure, peak, name, start, stop):
    first = peak+round(start*SAMPLE_RATE)
    last = peak+round(stop*SAMPLE_RATE)
    low_hz = 200. if name == "attack" else 20.
    return audio_band_window(pressure[first:last], taper=True,
                             sr=SAMPLE_RATE, low_hz=low_hz)


@lru_cache(maxsize=16)
def dominant_tap_windows(spacing, contact: TapContact):
    """Predict frequency and retention in each canonical PCM window."""
    hz, pressures, audible = _mode_pressures(spacing, contact)
    return {
        name: _window_prediction(
            hz, pressures, audible, start, stop,
            low_hz=200. if name == "attack" else 20.)
        for name, (start, stop) in WINDOWS.items()
    }


@lru_cache(maxsize=16)
def dominant_tap_hann_windows(spacing, contact: TapContact):
    """Predict peak-relative Hann metrics from the same coherent pressure."""
    hz, pressures, audible = _mode_pressures(spacing, contact)
    outside = (hz < 20.0) | (hz > AUDIO_BAND_HZ)
    pressure = pressures[~outside & audible].sum(axis=0)
    peak = int(np.argmax(abs(pressure[:round(.008*SAMPLE_RATE)])))
    return {
        name: _hann_prediction(pressure, peak, name, start, stop)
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
