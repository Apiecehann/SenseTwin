"""Bounded calibrated pressure transients for measured direct impacts."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from ..core.constants import AIR_IMPEDANCE, C_AIR, SR
from .listener import active_listener, register_source_position
from .listener_geometry import retarded_geometry

IMPACT_ETA = 0.1
_MIN_DURATION_S = 0.005
_MAX_DURATION_S = 0.025
_FULL_FIELD_SCALE = 4.0 * np.pi / (AIR_IMPEDANCE * SR)


@dataclass(frozen=True)
class ImpactTransientInput:
    """Physical event inputs before modal radiation is reserved."""

    energy_j: float
    material: tuple[str, ...]
    normal: tuple[float, float, float]
    position_m: tuple[float, float, float]
    time_s: float
    contact_duration_s: float


@dataclass(frozen=True)
class ImpactTransientEvent:
    """One fixed-length source pulse and its calibrated energy debit."""

    source: ImpactTransientInput
    envelope: np.ndarray
    pressure: np.ndarray
    reserved_j: float
    radiated_j: float

    @property
    def samples(self) -> int:
        return len(self.pressure)

    @property
    def efficiency(self) -> float:
        if self.source.energy_j <= 0.0:
            return 0.0
        return self.radiated_j / self.source.energy_j


@dataclass(frozen=True)
class ImpactTransient:
    """Deterministic event pulses with no clip-sized source history."""

    events: tuple[ImpactTransientEvent, ...]
    eta: float = IMPACT_ETA

    def calibrate(self, reserved_j) -> ImpactTransient:
        """Allocate only the unspent fraction of each event's radiation cap."""
        values = tuple(reserved_j)
        if len(values) != len(self.events):
            raise ValueError("reserved energy must align with transient events")
        return replace(self, events=tuple(
            _calibrated(event, reserved, self.eta)
            for event, reserved in zip(self.events, values)))

    def render_into(self, audio, base: int = 0, indices=None) -> None:
        """Add source-domain audit audio or propagated listener pressure."""
        selected = range(len(self.events)) if indices is None else indices
        for index in selected:
            _render_event(audio, self.events[index], base)


def build_impact_transient(inputs, *, eta: float = IMPACT_ETA
                           ) -> ImpactTransient:
    """Freeze bounded sin^4 pulses; calibration only attenuates them."""
    _require_eta(eta)
    events = tuple(_build_event(value) for value in inputs)
    return ImpactTransient(events, eta).calibrate(np.zeros(len(events)))


def _require_eta(eta: float) -> None:
    if not math.isfinite(eta) or not 0.0 <= eta < 1.0:
        raise ValueError("impact efficiency must be finite and in [0, 1)")


def _build_event(source: ImpactTransientInput) -> ImpactTransientEvent:
    energy = _nonnegative(source.energy_j, "event energy")
    duration = float(source.contact_duration_s)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("contact duration must be finite and nonnegative")
    position = _point(source.position_m, "source position")
    normal = _point(source.normal, "contact normal")
    onset = float(source.time_s)
    if not math.isfinite(onset) or onset < 0.0:
        raise ValueError("event time must be finite and nonnegative")
    clean = replace(source, energy_j=energy, position_m=position,
                    normal=normal, time_s=onset)
    samples = round(_pulse_duration(duration) * SR)
    phase = np.arange(samples, dtype=np.float64) / samples
    envelope = np.sin(np.pi * phase) ** 4
    envelope[0] = envelope[-1] = 0.0
    return ImpactTransientEvent(clean, envelope, np.zeros(samples), 0.0, 0.0)


def _pulse_duration(contact_duration_s: float) -> float:
    return min(_MAX_DURATION_S,
               max(_MIN_DURATION_S, 4.0 * contact_duration_s))


def _point(value, name: str) -> tuple[float, float, float]:
    values = np.asarray(value, dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a finite triple")
    return tuple(float(item) for item in values)


def _nonnegative(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


def _calibrated(event: ImpactTransientEvent, reserved: float,
                eta: float) -> ImpactTransientEvent:
    energy = event.source.energy_j
    reserve = min(energy, _nonnegative(reserved, "reserved energy"))
    remaining = max(0.0, energy - reserve)
    budget = min(eta * remaining, max(0.0, eta * energy - reserve))
    norm = float(np.sum(event.envelope ** 2))
    if budget <= 0.0 or norm <= 0.0:
        return replace(event, reserved_j=reserve, pressure=np.zeros_like(
            event.pressure), radiated_j=0.0)
    pressure = _budget_pressure(event, budget, norm)
    measured = float(np.sum(pressure ** 2)) * _FULL_FIELD_SCALE
    if measured > budget:
        pressure *= math.sqrt(budget / measured)
        measured = budget
    return replace(event, reserved_j=reserve, pressure=pressure,
                   radiated_j=measured)


def _budget_pressure(event, budget, norm):
    scale = budget / (_FULL_FIELD_SCALE * norm)
    if not math.isfinite(scale):
        raise ValueError("calibrated impact pressure must be finite")
    pressure = event.envelope * math.sqrt(scale)
    if not np.all(np.isfinite(pressure)):
        raise ValueError("calibrated impact pressure must be finite")
    return pressure


def _render_event(audio, event: ImpactTransientEvent, base: int) -> None:
    listener = active_listener.get()
    if listener is None:
        _add_source(audio, event.pressure, event.source.time_s, base)
        return
    _add_listener(audio, event, listener, base)


def _add_source(audio, pressure, time_s: float, base: int) -> None:
    onset = round(time_s * SR) - base
    first = max(0, onset)
    offset = max(0, -onset)
    count = min(len(pressure) - offset, len(audio) - first)
    if count > 0:
        audio[first:first + count] += pressure[offset:offset + count]
        if not np.all(np.isfinite(audio[first:first + count])):
            raise ValueError("impact source audio must be finite")


def _listener_span(event, listener, n: int, base: int):
    position = np.asarray(event.source.position_m)
    bounds = listener.position_bounds
    if bounds is None:
        return None
    low, high = bounds
    distance = float(np.linalg.norm(np.maximum(np.abs(low - position),
                                               np.abs(high - position))))
    margin = math.ceil(distance * SR / C_AIR) + 2
    onset = round(event.source.time_s * SR) - base
    first = max(0, onset)
    stop = min(n, onset + event.samples + margin)
    return (first, stop) if stop > first else None


def _add_listener(audio, event, listener, base: int) -> None:
    span = _listener_span(event, listener, len(audio), base)
    if span is None:
        return
    first, stop = span
    position = np.asarray(event.source.position_m)
    distance, retarded = retarded_geometry(
        position, listener, len(audio), (first, stop))
    axis = np.arange(event.samples, dtype=np.float64)
    delayed = np.interp(retarded - round(event.source.time_s * SR) + base,
                        axis, event.pressure, left=0.0, right=0.0)
    direction = listener.positions[first:stop] - position
    cosine = np.abs(np.sum(direction * event.source.normal, axis=1))
    directivity = np.clip(cosine / distance, 0.0, 1.0)
    audio[first:stop] += delayed * directivity / distance
    if not np.all(np.isfinite(audio[first:stop])):
        raise ValueError("propagated impact pressure must be finite")
    register_source_position(position, event.source.time_s)
