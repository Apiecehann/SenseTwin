"""Independent center-tap audibility and window-specific modal dominance.

A mode is audible when the center strike excites it and its area-mean
radiation is nonzero. Each window maximizes center-drive times coherent
Rayleigh pressure gain, weighted by damped-oscillator energy in that window.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import eigh

WINDOWS = {"attack": (0., .008), "body": (.008, .04),
           "tail": (.04, .12)}
TAP_POINT = np.array([[-.0002, 0., 0.]])
TAP_BAND_HZ = (20., 1200.)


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


def _window_energy(amplitude, gamma, start, stop):
    decay = np.exp(-2*gamma*start)
    decay *= -np.expm1(-2*gamma*(stop-start))/(2*gamma)
    return amplitude**2*decay


def _window_prediction(hz, amplitude, gamma, audible, start, stop):
    energy = _window_energy(amplitude, gamma, start, stop)
    outside = (hz < TAP_BAND_HZ[0]) | (hz > TAP_BAND_HZ[1])
    energy[outside | ~audible] = 0.
    index = int(np.argmax(energy))
    near = np.abs(hz-hz[index]) <= 240.
    retention = 100*energy[near].sum()/energy.sum()
    return {"frequency_hz": float(hz[index]),
            "max_240hz_pct": float(retention)}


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


def dominant_tap_windows(spacing):
    """Predict frequency and retention in each canonical PCM window."""
    hz, drive, gamma, audible = _tap_state(spacing)
    amplitude = np.abs(drive)
    return {name: _window_prediction(hz, amplitude, gamma, audible,
                                     start, stop)
            for name, (start, stop) in WINDOWS.items()}


def dominant_tap_settling_ms(spacing):
    """Predict -30 dB settling from the coherent multimodal free decay."""
    from scripts.measure_single_tap import measure

    hz, drive, gamma, audible = _tap_state(spacing)
    band = (hz >= TAP_BAND_HZ[0]) & (hz <= TAP_BAND_HZ[1]) & audible
    time = np.arange(24000)/48000.
    phase = np.angle(drive[band, None])
    tone = np.sin(2*np.pi*hz[band, None]*time + phase)
    pressure = np.sum(
        np.abs(drive[band, None])*np.exp(-gamma[band, None]*time)*tone,
        axis=0)
    return measure(pressure.astype(np.float32), 48000., 0.)["t30_ms"]


def dominant_tap_modes(spacing):
    """Return only the dominant frequency predicted for each PCM window."""
    windows = dominant_tap_windows(spacing)
    return {name: row["frequency_hz"] for name, row in windows.items()}
