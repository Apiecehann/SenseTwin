"""Measured direct-impact sources independent of modal decomposition."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from ..core.constants import AIR_IMPEDANCE, C_AIR, SR
from .listener import active_listener, register_source_position
from .listener_geometry import retarded_geometry

_FULL_FIELD_SCALE = 4.0 * np.pi / (AIR_IMPEDANCE * SR)


@dataclass(frozen=True)
class ImpactTransientInput:
    """One compiled direct source from measured contact physics."""

    energy_j: float
    material: tuple[str, ...]
    normal: tuple[float, float, float]
    position_m: tuple[float, float, float]
    time_s: float
    pressure: np.ndarray
    prescribed: bool = False


@dataclass(frozen=True)
class ImpactTransientEvent:
    """One fixed source waveform and its physical energy debit."""

    source: ImpactTransientInput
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
    """Deterministic compiled event pulses with no clip-sized history."""

    events: tuple[ImpactTransientEvent, ...]

    def calibrate(self, reserved_j) -> ImpactTransient:
        """Record modal debit without changing measured direct radiation."""
        values = tuple(reserved_j)
        if len(values) != len(self.events):
            raise ValueError(
                "reserved energy must align with transient events")
        return replace(self, events=tuple(
            _debited(event, reserved)
            for event, reserved in zip(self.events, values)))

    def render_into(self, audio, base: int = 0, indices=None) -> None:
        """Add source-domain audit audio or propagated listener pressure."""
        selected = range(len(self.events)) if indices is None else indices
        for index in selected:
            _render_event(audio, self.events[index], base)


def build_impact_transient(inputs) -> ImpactTransient:
    """Freeze compiled source waveforms without a synthesized efficiency."""
    events = tuple(_build_event(value) for value in inputs)
    return ImpactTransient(events).calibrate(np.zeros(len(events)))


def _build_event(source: ImpactTransientInput) -> ImpactTransientEvent:
    energy = _nonnegative(source.energy_j, "event energy")
    position = _point(source.position_m, "source position")
    normal = _point(source.normal, "contact normal")
    onset = _event_time(source.time_s)
    clean = replace(source, energy_j=energy, position_m=position,
                    normal=normal, time_s=onset)
    pressure, measured = _compiled_pressure(clean)
    clean = replace(clean, pressure=pressure)
    return ImpactTransientEvent(clean, pressure, 0.0, measured)


def _event_time(value):
    onset = float(value)
    if not math.isfinite(onset) or onset < 0.0:
        raise ValueError("event time must be finite and nonnegative")
    return onset


def _compiled_pressure(source):
    pressure = _pressure_array(source.pressure)
    measured = _source_energy(pressure)
    if not math.isfinite(measured):
        raise ValueError("Nonfinite direct radiation energy")
    if not source.prescribed:
        _require_source_budget(measured, source.energy_j)
    return pressure, measured


def _pressure_array(value):
    pressure = np.array(value, dtype=np.float64, copy=True)
    if pressure.ndim != 1 or not len(pressure) or not np.all(np.isfinite(
            pressure)):
        raise ValueError("compiled direct source must be finite and nonempty")
    return pressure


def _require_source_budget(measured, energy):
    if measured <= 0.0:
        raise ValueError("compiled direct source must radiate positive energy")
    if measured > energy:
        raise ValueError("compiled direct source exceeds event energy")


def _source_energy(pressure) -> float:
    return float(np.sum(pressure ** 2) * _FULL_FIELD_SCALE)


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


def _calibrated(event: ImpactTransientEvent,
                reserved: float) -> ImpactTransientEvent:
    """Compatibility alias: modal accounting never edits direct pressure."""
    return _debited(event, reserved)


def _debited(event: ImpactTransientEvent,
             reserved: float) -> ImpactTransientEvent:
    reserve = _nonnegative(reserved, "reserved energy")
    return replace(event, reserved_j=reserve,
                   radiated_j=_source_energy(event.pressure))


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
    directivity = _directivity(event, direction, distance)
    audio[first:stop] += delayed * directivity / distance
    if not np.all(np.isfinite(audio[first:stop])):
        raise ValueError("propagated impact pressure must be finite")
    register_source_position(position, event.source.time_s)


def _directivity(event, direction, distance):
    normal = np.asarray(event.source.normal, dtype=np.float64)
    norm = float(np.linalg.norm(normal))
    if norm <= 0.0:
        raise ValueError("contact normal must be nonzero")
    cosine = np.sum(direction * normal, axis=1) / norm
    return cosine / distance
