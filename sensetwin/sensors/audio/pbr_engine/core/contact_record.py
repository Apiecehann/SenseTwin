"""One contact's identity, kind and force history before a body model sees it.

A contact is an interval on a pair of ports and a force history. The ports
name the two objects and the faces they meet on; the direction says which way
the force pushes the ported body, so a face port's scalar drive becomes a
signed one. A contact that presses on a declared port must state that
direction, because the port's own normal is the surface it sits on, not the
force crossing it.

A record also states which kind of contact it is. A strike is one impulse and
no force history; a hold is a force history and no impulse; a measurement is
a load with no port identity at all. The kind is declared, never inferred from
a force or a duration, so no threshold can reclassify a sustained contact as a
transient one. A strike owns the hold records that follow it, so the two roles
travel as two records instead of one ambiguous packet.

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
    """One contact between two ports, with its kind and force history."""

    time_s: float
    port_a: str = ""
    port_b: str = ""
    normal: tuple[float, float, float] | None = None
    impulse_ns: float | None = None
    duration_s: float | None = None
    peak_force_n: float | None = None
    intervals: tuple[LoadInterval, ...] = ()
    kind: str = "strike"
    holds: tuple[ContactRecord, ...] = ()
    source: str = "authored"
    collision_id: str | None = None

    def __post_init__(self) -> None:
        _check_time(self.time_s)
        _check_identity(self.port_a, self.port_b, self.normal)
        _check_summary(self.impulse_ns, self.duration_s, self.peak_force_n)
        object.__setattr__(self, "intervals", _intervals(self.intervals))
        object.__setattr__(self, "holds", _holds(self.holds))
        _check_source(self.source)
        _check_collision_id(self.collision_id)
        _check_kind(self)

    @classmethod
    def measured(cls, time_s: float, summary, holds=(),
                 collision_id: str | None = None) -> ContactRecord:
        """A strike from an optional (impulse, duration, peak) summary."""
        fields = dict(time_s=time_s, holds=holds, collision_id=collision_id)
        if summary:
            fields.update(impulse_ns=summary[0], duration_s=summary[1],
                          peak_force_n=summary[2])
        return cls(**fields)

    @classmethod
    def sustained(cls, time_s: float, duration_s: float, force_n: float,
                  compliance_m_n: float = 0.0, *, port_a: str = "",
                  port_b: str = "",
                  normal: tuple[float, float, float] | None = None,
                  source: str = "authored",
                  ) -> ContactRecord:
        """A sustained contact: one force span and no impulse."""
        span = (0.0, duration_s, force_n, compliance_m_n)
        return cls(time_s=time_s, port_a=port_a, port_b=port_b,
                   normal=normal, intervals=(span,), kind="hold",
                   source=source)

    @property
    def measured_load(self) -> tuple[float, float, float] | None:
        """The contact as the legacy (impulse, duration, peak force) triple."""
        if self.impulse_ns is None:
            return None
        return (self.impulse_ns, self.duration_s, self.peak_force_n)

    @property
    def load_intervals(self) -> tuple[tuple[float, ...], ...]:
        """The contact as plain (start, duration, force, compliance) rows.

        A strike projects the holds it owns, each start measured from the
        strike; a hold reports its own span.
        """
        rows = self.intervals
        if self.holds:
            return tuple((_offset(hold.time_s, self.time_s),) + tuple(row[1:])
                         for hold in self.holds for row in hold.intervals)
        return tuple(tuple(each) for each in rows)

    @property
    def is_measured(self) -> bool:
        """Whether a load packet measured this contact's impulse."""
        return self.impulse_ns is not None

    @property
    def is_sustained(self) -> bool:
        """Whether this contact is a sustained span rather than a strike."""
        return self.kind == "hold"


def _check_source(source: str) -> None:
    if not isinstance(source, str) or not source.strip():
        raise ContactRecordError("Contact source must be a non-empty string")

def _check_collision_id(value) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ContactRecordError("collision_id must be a non-empty string")


def _check_time(time_s: float) -> None:
    if not math.isfinite(time_s) or time_s < 0.0:
        raise ContactRecordError(
            "Contact time must be finite and non-negative")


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


def _holds(entries) -> tuple[ContactRecord, ...]:
    """The hold records a strike owns, in time order."""
    checked = tuple(entries)
    for index, entry in enumerate(checked):
        if not isinstance(entry, ContactRecord):
            raise ContactRecordError(
                f"Hold {index} must be a contact record"
            )
        if entry.kind != "hold":
            raise ContactRecordError(f"Hold {index} must be a hold record")
    times = [entry.time_s for entry in checked]
    if times != sorted(times):
        raise ContactRecordError("Contact holds must be in time order")
    return checked


def _check_kind(record: ContactRecord) -> None:
    """Reject a kind the record's own payload contradicts."""
    check = _KIND_CHECKS.get(record.kind)
    if check is None:
        raise ContactRecordError(f"Unknown contact kind {record.kind!r}")
    check(record)


def _check_strike(record: ContactRecord) -> None:
    if record.intervals:
        raise ContactRecordError(
            "A strike states one impulse, not a force history; "
            "hold records carry the spans"
        )


def _check_hold(record: ContactRecord) -> None:
    if not record.intervals:
        raise ContactRecordError("A hold needs a force history")
    _check_hold_payload(record)


def _check_hold_payload(record: ContactRecord) -> None:
    if record.impulse_ns is not None:
        raise ContactRecordError("A hold states a span, not an impulse")
    if record.holds:
        raise ContactRecordError("A hold owns no further holds")
    if any(span.duration_s <= 0.0 for span in record.intervals):
        raise ContactRecordError("A hold span must have a positive length")


def _check_measurement(record: ContactRecord) -> None:
    if record.port_a or record.port_b:
        raise ContactRecordError(
            "A measurement has no port identity; it is not a contact"
        )
    if record.impulse_ns is not None or record.holds:
        raise ContactRecordError(
            "A measurement is a load reading, not an event"
        )


_KIND_CHECKS = {
    "strike": _check_strike,
    "hold": _check_hold,
    "measurement": _check_measurement,
}
KINDS = tuple(_KIND_CHECKS)


def _offset(hold_time_s: float, strike_time_s: float) -> float:
    """A hold's start measured from the strike that owns it."""
    return max(0.0, hold_time_s - strike_time_s)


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
