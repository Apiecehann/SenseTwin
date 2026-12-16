"""Authored-evidence guards for bounded automatic-contact application."""
from __future__ import annotations


def core_preloads(existing, generated):
    return tuple(item for item in existing
                 if getattr(item, "source", None) != "telemetry") + generated


def reject_mixed_authored_friction(observation):
    if not observation.friction_sources:
        return
    if any(event.contact is not None and event.contact.source == "authored"
           for event in observation.events):
        raise ValueError("authored events cannot mix with measured friction")


def observation_duration(reader):
    duration = getattr(reader, "duration_s", None)
    if duration is not None:
        return duration
    return getattr(getattr(reader, "scene", None), "duration_s", float("inf"))


def row_overlaps(row, start, stop):
    return row.end_s > start and row.start_s < stop
