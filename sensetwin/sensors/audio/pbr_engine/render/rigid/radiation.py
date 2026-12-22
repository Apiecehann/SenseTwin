"""Listener-independent direct radiation fragments for compiled contacts."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from ...core.filters import fftconvolve
from ...core.filters import butter, lfilter, sosfilt

from ...core.constants import SR


@dataclass(frozen=True)
class RadiationEvent:
    """One contact's source tracks before microphone propagation."""

    contact: object
    event_index: int
    force: np.ndarray
    derivative: np.ndarray
    sources: tuple[np.ndarray, ...]
    coordinate_frame: str = "group"
    normal: tuple[float, float, float] | None = None


def build_radiation_events(renderer, plan, pulses, derivatives, n, seed):
    """Build every direct source once, preserving contact and source order."""
    width = plan.acoustic_transit_s * SR
    u = np.minimum(np.arange(math.ceil(width) + 1) / width, 1.0)
    aperture = np.diff(u * u * (3 - 2 * u))
    events = []
    for index, (contact, force, slope) in enumerate(
            zip(plan.contacts, pulses, derivatives)):
        start = math.floor(contact.time_s * SR)
        stride = renderer._contact_pulse_stride(contact)
        force, slope = force[:stride], slope[:stride]
        count = min(n - start, len(force) + len(aperture) - 1
                    + math.ceil(8 * SR / contact.cutoff_hz))
        size = min(count, len(force))
        direct = fftconvolve(slope[:size], aperture)[:count]
        sources = _event_sources(
            renderer, plan, contact, force, direct, size, count, start, seed)
        events.append(RadiationEvent(
            contact, index, force, slope, tuple(sources),
            normal=contact.normal))
    return tuple(events)


def _event_sources(renderer, plan, contact, force, direct, size, count,
                   start, seed):
    from .mixin import _contact_front_source

    sources = [_contact_front_source(
        plan, contact, force, direct, size, count, start, seed)]
    sources.extend(_skin_sources(contact, force, size, count))
    sources.extend(_panel_sources(contact, force, count, start))
    sources.extend(_port_sources(
        renderer, contact, force, count, start, seed))
    return sources


def dipole_directivity(listener, position, normal, first, stop):
    """Signed compact-dipole projection; modal gains already include theirs."""
    if normal is None:
        return 1.0
    axis = np.asarray(normal, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError("contact normal must be nonzero")
    direction = listener.positions[first:stop] - np.asarray(position)
    distance = np.linalg.norm(direction, axis=1)
    return np.sum(direction * axis, axis=1) / (norm * distance)


def _skin_sources(contact, force, size, count):
    if not contact.skin_pa_per_n:
        return ()
    skin = np.zeros(count)
    skin[:size] = force[:size] * contact.skin_pa_per_n
    lowpass = butter(
        2, min(0.45 * SR, 0.5 / contact.law.tau_c_s),
        fs=SR, output="sos")
    return (sosfilt(lowpass, skin),)


def _panel_sources(contact, force, count, start):
    sources = []
    for pressure, low, high in contact.panel_fronts:
        high = min(high, 0.45 * SR)
        if low >= high:
            continue
        length = min(count, len(force)
                     + math.ceil(8 * SR / (2 * math.pi * low)))
        drive = np.zeros(length)
        drive[:min(length, len(force))] = force[:length]
        band = butter(1, [low, high], btype="bandpass", fs=SR, output="sos")
        sources.append(pressure * sosfilt(band, drive))
    return sources


def _port_sources(renderer, contact, force, count, start, seed):
    sources = []
    for index, port in enumerate(contact.volume_radiators):
        pressure = _port_pressure(
            port, force, count, contact.cutoff_hz)
        sources.append(_vent_pressure(
            renderer, port, pressure, start, seed, index))
    return sources


def _vent_pressure(renderer, port, pressure, start, seed, index):
    if not port.vent_time_s:
        return pressure
    release = -math.expm1(-1 / (SR * port.vent_time_s))
    pressure = lfilter([release], [1.0, release - 1.0], pressure)
    if port.puff_pa_per_n:
        scattered = renderer._porous_breath(
            pressure, port.breath_band_hz, (seed, start, index))
        pressure += scattered * (
            port.puff_pa_per_n / port.pressure_per_n)
    return pressure


def _port_pressure(port, force, count, cutoff_hz):
    gamma = math.log(1000) / port.rt60_s
    omega_sq = (2 * math.pi * port.frequency_hz) ** 2 + gamma ** 2
    k = 2 * SR
    denominator = [k * k + 2 * gamma * k + omega_sq,
                   2 * (omega_sq - k * k), k * k - 2 * gamma * k + omega_sq]
    numerator = np.array([1.0, -2.0, 1.0]) * k * k * port.pressure_per_n
    length = min(count, len(force) + math.ceil(2 * port.rt60_s * SR))
    padded = np.zeros(length)
    padded[:min(length, len(force))] = force[:length]
    pressure = lfilter(numerator, denominator, padded)
    spread_sq = (1 / port.coherent_bandwidth_hz ** 2
                 - 1 / cutoff_hz ** 2)
    if spread_sq > (2 / SR) ** 2:
        lowpass = butter(
            2, 1 / math.sqrt(spread_sq), fs=SR, output="sos")
        pressure = sosfilt(lowpass, pressure)
    return pressure
