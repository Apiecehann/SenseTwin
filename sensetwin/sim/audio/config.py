"""Explicit configuration for the bounded device-audio step integration."""
from __future__ import annotations

from sensetwin.sim.backends import configclass

__all__ = ["AudioSourceCfg"]


@configclass
class AudioSourceCfg:
    """Opt one observed audio sensor into pre-step device source simulation."""

    sensor: str = "mic"
    material: str = "plastic_hard_2"
    device: str | None = None
    impulse_force_threshold_n: float = 0.65
