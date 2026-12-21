"""Modal kernels, band filters and driven mode sets."""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import butter, lfilter, sos2zpk, sosfilt

from ..listener import (
    current_listener,
    listener_gain_track,
    propagate_compact,
    register_source_position,
)


_SOURCE_BODIES = (
    "specimen", "deforming_surface", "grain_contacts", "source",
    "liquid", "basin", "cup", "vessel", "support", "receiver",
)


def _anchor_candidates(obs, names, event):
    """Declared event and scene anchors in explicit priority order."""
    candidates = []
    if event is not None:
        candidates.append(("event.position_m", event.position_m))
    for name in (*names, *_SOURCE_BODIES):
        body = obs.scene_bodies.get(name, {})
        candidates.append((f"scene_bodies[{name!r}].center_m",
                           body.get("center_m")))
    return candidates


def _anchor_point(label, value):
    """Validate one declared anchor without inventing a fallback position."""
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError(
            f"Invalid listener source anchor {label}: {value!r}")
    register_source_position(point)
    return point


def _first_anchor(obs, names, event):
    """Return the first valid declared anchor or fail explicitly."""
    for label, value in _anchor_candidates(obs, names, event):
        if value is not None:
            return _anchor_point(label, value)
    raise ValueError(
        "Spatial listener rendering requires scene_bodies center_m or "
        "event.position_m for the mechanism source anchor")


def listener_anchor(obs, *names, event=None):
    """Resolve a declared physical anchor only for spatial listener renders."""
    if current_listener() is None:
        return None
    return _first_anchor(obs, names, event)


def project_source(strength, obs, *names, event=None):
    """Project an unresolved source-strength track directly to the listener."""
    if current_listener() is None:
        return strength
    return propagate_compact(
        np.asarray(strength, dtype=np.float64),
        listener_anchor(obs, *names, event=event),
        len(strength),
    )


def signed_pressure(tracks):
    """Superpose simultaneous pressure without changing phase or gain."""
    iterator = iter(tracks)
    result = np.array(next(iterator, ()), dtype=np.float64, copy=True)
    for track in iterator:
        result += track
    return result


def _driven_channels(source, bank, sr):
    """Bank dynamics without any receiver-dependent radiation gain."""
    mobility = bank.per_event_pickup_gains[0] / np.sqrt(bank.mass_kg)
    norm = np.linalg.norm(mobility)
    channels = np.zeros((len(bank.frequency_hz), len(source)))
    if norm == 0:
        return channels
    for index, (hz, rt, mass, overlap) in enumerate(zip(
            bank.frequency_hz, bank.rt60_s, bank.mass_kg, mobility / norm)):
        gamma = math.log(1000.0) / rt
        w = 2.0 * math.pi * hz
        wd = w / sr
        decay = math.exp(-gamma / sr)
        a1 = -2.0 * decay * math.cos(wd)
        b1 = -decay * (math.cos(wd) + (gamma / w) * math.sin(wd))
        channel = lfilter([1., b1], [1., a1, decay**2], source)
        channels[index] = overlap * math.sqrt(2 / mass) * channel
    return channels


def _traction_channels(bank, force, renewal, cutoff, sr):
    """Per-mode velocity channels before the radiation readout."""
    channels = np.zeros((len(bank.frequency_hz), len(force)))
    weights = bank.radiation_magnitude/np.sqrt(bank.mass_kg)
    norm = max(float(np.sum(weights)), 1.e-15)
    for index, (hz, rt) in enumerate(zip(
            bank.frequency_hz, bank.rt60_s)):
        pole = math.exp(-math.log(1000) / (rt * sr))
        b = (1 - pole * pole) / 2
        coherent = cutoff / np.hypot(cutoff, hz)
        drive = force + coherent * renewal / math.sqrt(b)
        channels[index] = lfilter(
            [b, 0., -b],
            [1., -2 * pole * math.cos(2 * math.pi * hz / sr), pole * pole],
            drive) * weights[index]/norm/math.sqrt(
                bank.radiation_magnitude[index])
    return channels


def _read_modal(bank, channels, n):
    """Read complex gains statically or at every moving-listener sample."""
    gain = listener_gain_track(bank, n)
    if gain.ndim == 1:
        return np.sum(channels * gain[:, None], axis=0)
    return np.sum(channels * gain, axis=0)


def _filter_duration(sos, sr, lo):
    # Integrate until the slowest pole's energy falls below 1e-10.
    _, poles, _ = sos2zpk(sos)
    radius = np.clip(np.max(abs(poles)), 1.e-12, 1 - 1.e-12)
    length = math.ceil(math.log(1.e-10) / (2 * math.log(radius)))
    chunk = max(256, min(4096, math.ceil(12 * sr / lo)))
    return min(max(chunk, length), int(60 * sr)), chunk


def _filter_variance(sos, sr, lo):
    duration, chunk = _filter_duration(sos, sr, lo)
    state = np.zeros((sos.shape[0], 2))
    energy = 0.
    for start in range(0, duration, chunk):
        impulse = np.zeros(min(chunk, duration - start))
        impulse[0] = float(start == 0)
        response, state = sosfilt(sos, impulse, zi=state)
        energy += float(response @ response)
    return energy


def band_filter(signal, band, sr, order=3):
    """Calibrate the drive against white noise before filtering."""
    lo, hi = map(float, band)
    if not 0. < lo < hi < .5 * sr:
        raise ValueError(f"Invalid bandpass edges {band!r} for rate {sr}")
    sos = butter(order, (lo, hi), btype="bandpass", fs=sr, output="sos")
    variance = _filter_variance(sos, sr, lo)
    return sosfilt(sos, np.asarray(signal) / math.sqrt(variance))


def finite_sum(exponent, samples):
    """Sum a geometric train from sample zero through samples - 1."""
    return np.expm1(samples * exponent) / np.expm1(exponent)


def _mode_response(omega, rate, time):
    # Sum the finite geometric series for exp(-rate*n) sin²(omega*n).
    n = len(time)
    dc = finite_sum(-rate, n)
    pole = -rate + 2j * omega
    term = finite_sum(pole, n)
    power = (dc - term.real) / 2
    valid = power > 0
    gain = np.ones_like(power)
    gain[valid] = 1 / np.sqrt(power[valid])
    modes = gain * np.sin(omega * time) * np.exp(-rate * time / 2)
    modes[~valid[:, 0], :] = 0.
    modes[~valid[:, 0], 0] = 1.
    return modes


def modal_kernel(freq, rt, weights, sr):
    """Partition a unit drive before coherent modal superposition."""
    f = np.asarray(freq, dtype=float).ravel()
    r = np.asarray(rt, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    valid = (np.isfinite(f) & np.isfinite(r) & np.isfinite(w)
             & (f > 0.) & (f < .5 * sr) & (r > 0.) & (w > 0.))
    if not np.any(valid):
        return np.array([1.])
    f, r, w = f[valid], r[valid], w[valid]
    time = np.arange(max(2, math.ceil(sr * float(np.max(r)))))
    omega = 2 * math.pi * f[:, None] / sr
    rate = 2 * math.log(1000.) / (r[:, None] * sr)
    inputs = w / math.sqrt(w @ w)
    return inputs @ _mode_response(omega, rate, time)


def modal_overlap_factor(bank):
    """Normalize the summed variance of junction-driven damped modes."""
    if not len(bank.frequency_hz):
        return 1.
    weights = bank.radiation_magnitude/np.sqrt(bank.mass_kg)
    rate = math.log(1000.)/bank.rt60_s
    loss = rate[:, None]+rate
    separation = 2*math.pi*(bank.frequency_hz[:, None]-bank.frequency_hz)
    overlap = 2*np.sqrt(rate[:, None]*rate)*loss/(loss**2+separation**2)
    norm = math.sqrt(max(0., weights @ overlap @ weights))
    return np.sum(abs(weights))/norm if norm > 0. else 1.

def _legacy_traction_modes(bank, force, renewal, cutoff, sr):
    """Original one-metre traction readout retained bit-for-bit."""
    pressure = np.zeros(len(force))
    weights = bank.radiation_magnitude / np.sqrt(bank.mass_kg)
    norm = max(np.sum(np.abs(weights)), 1.e-15)
    for hz, rt, weight in zip(bank.frequency_hz, bank.rt60_s, weights):
        if not (0 < hz < .495*sr and rt > 0):
            continue
        pole = math.exp(-math.log(1000)/(rt*sr))
        b = (1-pole*pole)/2
        # Colored spatial slopes use the passive (unit peak) mobility.
        # For independent junction impulses b is the exact noise bandwidth.
        # Their coherent modal drive rolls off once at the patch transit rate.
        coherent = cutoff/np.hypot(cutoff, hz)
        drive = force + coherent*renewal/math.sqrt(b)
        pressure += weight/norm*lfilter([b, 0., -b], [1., -2*pole*math.cos(2*math.pi*hz/sr), pole*pole], drive)
    return pressure

def traction_modes(bank, force, renewal, cutoff, sr):
    """Velocity of damped modes under a common contact force."""
    if current_listener() is None:
        return _legacy_traction_modes(bank, force, renewal, cutoff, sr)
    channels = _traction_channels(bank, force, renewal, cutoff, sr)
    return _read_modal(bank, channels, len(force))


def _legacy_driven_modes(source, bank, sr):
    """Original one-metre driven readout retained bit-for-bit."""
    mobility = bank.per_event_pickup_gains[0]/np.sqrt(bank.mass_kg)
    norm = np.linalg.norm(mobility)
    result = np.zeros(len(source))
    if norm == 0:
        return result
    for hz, rt, mass, gain, overlap in zip(
            bank.frequency_hz, bank.rt60_s, bank.mass_kg,
            bank.radiation_magnitude, mobility/norm):
        # Exact damped-velocity Green function v(t) = exp(-gamma*t)*(cos(w*t) - (gamma/w)*sin(w*t)),
        # whose displacement integral vanishes cleanly at zero forcing.
        gamma = math.log(1000.0) / rt
        w = 2.0 * math.pi * hz
        wd = w / sr
        decay = math.exp(-gamma / sr)
        a1 = -2.0 * decay * math.cos(wd)
        b1 = -decay * (math.cos(wd) + (gamma / w) * math.sin(wd))
        amplitude = overlap*gain*math.sqrt(2/mass)
        result += amplitude*lfilter([1., b1], [1., a1, decay**2], source)
    return result


def driven_modes(source, bank, sr):
    """Pressure from signed square-root joule increments in a modal bank."""
    if current_listener() is None:
        return _legacy_driven_modes(source, bank, sr)
    channels = _driven_channels(source, bank, sr)
    return _read_modal(bank, channels, len(source))
