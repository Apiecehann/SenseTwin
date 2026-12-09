"""One contact's identity and force history, before any body model sees it.

A contact is an interval on a pair of ports and a force history. The ports
name the two objects and the faces they meet on; the direction says which way
the force pushes the ported body, so a face port's scalar drive becomes a
signed one. A contact that presses on a declared port must state that
direction, because the port's own normal is the surface it sits on, not the
force crossing it.

A telemetry contact names no port: the measured history is all it knows, and
the historical body model resolves the two ends itself. That is why the port
fields default to empty rather than to a guessed identity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

_UNIT_TOLERANCE = 1.0e-6


class LoadInterval(NamedTuple):
    """One measured load segment: its start, its length and its force."""

    start_s: float
    duration_s: float
    force_n: float
    compliance_m_n: float


class ContactRecordError(ValueError):
    """A contact record that cannot describe a physical contact."""


@dataclass(frozen=True)
class ContactRecord:
    """One contact between two ports, with its measured force history."""

    time_s: float
    port_a: str = ""
    port_b: str = ""
    normal: tuple[float, float, float] | None = None
    impulse_ns: float | None = None
    duration_s: float | None = None
    peak_force_n: float | None = None
    intervals: tuple[LoadInterval, ...] = ()

    def __post_init__(self) -> None:
        _check_time(self.time_s)
        _check_identity(self.port_a, self.port_b, self.normal)
        _check_summary(self.impulse_ns, self.duration_s, self.peak_force_n)
        object.__setattr__(self, "intervals", _intervals(self.intervals))

    @classmethod
    def measured(cls, time_s: float, summary, intervals=()) -> ContactRecord:
        """A contact from an optional (impulse, duration, peak) summary."""
        fields = dict(time_s=time_s, intervals=intervals)
        if summary:
            fields.update(impulse_ns=summary[0], duration_s=summary[1],
                          peak_force_n=summary[2])
        return cls(**fields)

    @property
    def measured_load(self) -> tuple[float, float, float] | None:
        """The contact as the legacy (impulse, duration, peak force) triple."""
        if self.impulse_ns is None:
            return None
        return (self.impulse_ns, self.duration_s, self.peak_force_n)

    @property
    def load_intervals(self) -> tuple[tuple[float, ...], ...]:
        """The contact as plain (start, duration, force, compliance) rows."""
        return tuple(tuple(each) for each in self.intervals)

    @property
    def is_measured(self) -> bool:
        """Whether a load packet measured this contact."""
        return self.impulse_ns is not None


def _check_time(time_s: float) -> None:
    if not math.isfinite(time_s) or time_s < 0.0:
        raise ContactRecordError("Contact time must be finite and non-negative")


def _check_identity(port_a: str, port_b: str,
                    normal: tuple[float, float, float] | None) -> None:
    _check_ports(port_a, port_b)
    if normal is not None:
        _check_direction(port_b, normal)


def _check_ports(port_a: str, port_b: str) -> None:
    for name, value in (("port_a", port_a), ("port_b", port_b)):
        if not isinstance(value, str):
            raise ContactRecordError(f"Contact {name} must be a string")


def _check_direction(port_b: str, normal) -> None:
    if not port_b:
        raise ContactRecordError(
            "A contact direction needs the ported body's port"
        )
    _check_normal(normal)


def _check_normal(normal) -> None:
    values = _numbers(normal, "normal")
    if len(values) != 3:
        raise ContactRecordError(
            "Contact normal must be three finite numbers"
        )
    norm = math.sqrt(sum(value * value for value in values))
    if abs(norm - 1.0) > _UNIT_TOLERANCE:
        raise ContactRecordError("Contact normal must be a unit vector")


def _check_summary(impulse_ns, duration_s, peak_force_n) -> None:
    values = (impulse_ns, duration_s, peak_force_n)
    missing = sum(value is None for value in values)
    if missing == len(values):
        return
    if missing:
        raise ContactRecordError(
            "A measured contact needs impulse, duration and peak together"
        )
    _non_negative("impulse_ns", impulse_ns)
    _non_negative("duration_s", duration_s)
    _non_negative("peak_force_n", peak_force_n)


def _intervals(entries) -> tuple[LoadInterval, ...]:
    """The load segments, validated and kept in time order."""
    checked = tuple(
        _interval(entry, index) for index, entry in enumerate(entries)
    )
    starts = [each.start_s for each in checked]
    if starts != sorted(starts):
        raise ContactRecordError(
            "Contact load intervals must be in time order"
        )
    return checked


def _interval(entry, index: int) -> LoadInterval:
    """One load segment as four finite non-negative numbers."""
    values = _numbers(entry, f"interval {index}")
    if len(values) != 4:
        raise ContactRecordError(
            f"Contact interval {index} must be four finite numbers"
        )
    if min(values[1:]) < 0.0 or values[0] < 0.0:
        raise ContactRecordError(
            f"Contact interval {index} must be non-negative"
        )
    return LoadInterval(*values)


def _numbers(values, where: str) -> tuple[float, ...]:
    """A sequence of finite floats, or a record error naming the place."""
    try:
        out = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ContactRecordError(
            f"Contact {where} must be finite numbers"
        ) from error
    if not all(math.isfinite(value) for value in out):
        raise ContactRecordError(f"Contact {where} must be finite numbers")
    return out


def _non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ContactRecordError(f"Contact {name} must be non-negative")
