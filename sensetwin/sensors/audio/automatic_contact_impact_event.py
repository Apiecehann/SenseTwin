"""Measured strike event with separate qualification provenance."""
from dataclasses import dataclass

from .pbr_engine.core.observation import (
    DiscreteStrikeEvent as _DiscreteStrikeEvent)


@dataclass(frozen=True)
class Rise:
    shapes: tuple[int, int]
    duration_s: float
    impulse_ns: float


@dataclass(frozen=True)
class Confirmation:
    world: int
    onset_s: float
    available_s: float
    rises: tuple[Rise, ...]


@dataclass
class AutomaticStrikeEvent(_DiscreteStrikeEvent):
    """Measured strike with durable impact-speed provenance."""

    v_impact_source: str = ""
    qualification_impulse_ns: float | None = None
    qualification_peak_force_n: float | None = None
    qualification_closing_speed_m_s: float | None = None
    closing_speed_source: str = ""
    confirmation: Confirmation | None = None


def impact_payload(event, row, candidate, batch, telemetry):
    """Keep absolute evidence clocks through event localization."""
    event.confirmation = Confirmation(
        row.world, candidate.first_contact_s, batch.time_s, candidate.rises)
    payload = {"kind": "impact", "source_id": row.source_id,
               "event": event, "telemetry": telemetry}
    if candidate.confirmed_s is not None:
        payload["confirmed_s"] = candidate.confirmed_s
    return payload
