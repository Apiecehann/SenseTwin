"""Immutable neutral telemetry records shared by protocols and sinks."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class Record:
    """One event, scalar observation, or aggregate summary."""

    kind: str
    name: str
    seq: int = 0
    step: int | None = None
    value: float | None = None
    fields: tuple[tuple[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-compatible representation of this record."""
        result: dict[str, Any] = {
            "seq": self.seq,
            "kind": self.kind,
            "name": self.name,
        }
        if self.step is not None:
            result["step"] = self.step
        if self.value is not None:
            result["value"] = self.value
        result.update(self.fields)
        return result


def event_record(
    name: str,
    fields: Mapping[str, Any],
    *,
    step: int | None = None,
) -> Record:
    """Freezes event fields so later caller mutation cannot alter history."""
    return Record(
        kind="event",
        name=str(name),
        step=step,
        fields=tuple(fields.items()),
    )


def scalar_record(
    name: str,
    value: float,
    *,
    step: int | None = None,
) -> Record:
    """Builds one numeric observation without retaining caller objects."""
    return Record(
        kind="scalar",
        name=str(name),
        step=step,
        value=float(value),
    )


def with_seq(record: Record, seq: int) -> Record:
    """Returns the record stamped by its owning ring."""
    return replace(record, seq=seq)
