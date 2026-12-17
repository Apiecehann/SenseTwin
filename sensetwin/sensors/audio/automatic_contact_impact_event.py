"""Measured strike event with separate qualification provenance."""
from dataclasses import dataclass

from .pbr_engine.core.observation import (
    DiscreteStrikeEvent as _DiscreteStrikeEvent)


@dataclass
class AutomaticStrikeEvent(_DiscreteStrikeEvent):
    """Measured strike with durable impact-speed provenance."""

    v_impact_source: str = ""
    qualification_impulse_ns: float | None = None
    qualification_peak_force_n: float | None = None
    qualification_closing_speed_m_s: float | None = None
    closing_speed_source: str = ""
