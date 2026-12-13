"""Shared contact impact impulse detector used by preview and dataset collectors."""

from __future__ import annotations

import numpy as np


def detect_contact_impacts(
    times: np.ndarray,
    forces: np.ndarray,
    speeds: np.ndarray,
) -> list[tuple[float, float, str]]:
    """Extracts discrete `(time_s, energy_j, 'contact_impact')` impulses from 30 Hz force/speed traces."""
    events: list[tuple[float, float, str]] = []
    delta = np.diff(forces, prepend=0.0)
    last = -1.0
    for index in range(4, len(delta)):
        event = impact_event(
            float(delta[index]),
            float(speeds[index]),
            float(forces[index - 1]),
            float(times[index]),
            last,
        )
        if event is None:
            continue
        events.append(event)
        last = float(times[index])
    return events


def impact_event(
    force_delta: float,
    speed: float,
    previous_force: float,
    time_s: float,
    last_time: float,
) -> tuple[float, float, str] | None:
    if not is_impact(force_delta, speed, previous_force, time_s, last_time):
        return None
    energy = min(0.08, max(0.002, 0.0018 * force_delta * (0.15 + speed)))
    return float(time_s), float(energy), "contact_impact"


def is_impact(
    force_delta: float,
    speed: float,
    previous_force: float,
    time_s: float,
    last_time: float,
) -> bool:
    if force_delta <= 2.0:
        return False
    if speed <= 0.025 and previous_force >= 0.25:
        return False
    return time_s - last_time >= 0.12
