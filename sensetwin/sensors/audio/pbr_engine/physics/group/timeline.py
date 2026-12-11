"""Compile sustained-contact intervals and route each strike in time.

The authored observation states objects, holds and events. Hold spans supply
the interval boundaries; no amplitude or duration threshold classifies a
contact. Each half-open interval compiles its own connected components, and an
event on a boundary belongs to the interval that starts there. Rendering each
interval over the full clip keeps the old modes ringing while the new group
starts from rest.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ...core.contact_force import MeasuredContactPreload
from ...core.contact_record import ContactRecord
from ...core.observation import DiscreteStrikeEvent
from .model import GroupObjectError
from .plan import CompiledGroupPlan, compile_group_plan


@dataclass(frozen=True)
class CompiledGroupInterval:
    """One active contact set and the strikes that belong to its interval."""

    start_s: float
    end_s: float
    plan: CompiledGroupPlan
    events: tuple[DiscreteStrikeEvent, ...]


@dataclass(frozen=True)
class GroupTimelineDiagnostics:
    """Counts and named decisions made while compiling the timeline."""

    n_intervals: int
    n_groups: int
    n_events: int
    filtered_events: int
    sliding_groups: tuple[str, ...]


@dataclass(frozen=True)
class CompiledGroupTimeline:
    """Every event-bearing interval of one authored group observation."""

    objects: tuple
    intervals: tuple[CompiledGroupInterval, ...]
    events: tuple[DiscreteStrikeEvent, ...]
    diagnostics: GroupTimelineDiagnostics


def compile_group_timeline(objects, holds, events, duration_s, loads=(), *,
                           friction: float = 0.0,
                           preloads=()) -> CompiledGroupTimeline:
    """Compile the contact sets that sustained records define over time."""
    members = tuple(objects)
    records = tuple(holds)
    strikes = tuple(events)
    measured = _checked_preloads(preloads)
    duration = _duration(duration_s)
    spans = _hold_spans(records, duration)
    kept, filtered = _renderable_events(strikes, duration)
    boundaries = _boundaries(spans, duration, kept if measured else ())
    intervals = tuple(
        item for start, end in zip(boundaries, boundaries[1:])
        if (item := _interval(members, records, spans, kept, loads, friction,
                              measured, start, end)) is not None
    )
    return CompiledGroupTimeline(
        members, intervals, kept,
        _diagnostics(intervals, kept, filtered),
    )


def _duration(value):
    if not math.isfinite(value) or value <= 0.0:
        raise GroupObjectError("A group timeline needs a positive duration")
    return float(value)


def _hold_spans(holds, duration):
    """Every hold's absolute spans, validated against the clip."""
    rows = []
    for hold in holds:
        _check_hold(hold)
        spans = tuple(
            (hold.time_s + row.start_s,
             hold.time_s + row.start_s + row.duration_s)
            for row in hold.intervals
        )
        for start, end in spans:
            _check_span(start, end, duration)
        rows.append(spans)
    return tuple(rows)


def _check_hold(hold):
    if not isinstance(hold, ContactRecord) or hold.kind != "hold":
        raise GroupObjectError("A group timeline reads sustained records")


def _check_span(start, end, duration):
    if start < 0.0 or end > duration:
        raise GroupObjectError("A group hold must lie inside the clip")


def _boundaries(spans, duration, events=()):
    points = {0.0, duration}
    for rows in spans:
        for start, end in rows:
            points.update((start, end))
    points.update(event.time_s for event in events)
    return tuple(sorted(points))


def _renderable_events(events, duration):
    kept = []
    filtered = 0
    for event in events:
        if not _keep_event(event, duration):
            filtered += 1
            continue
        kept.append(event)
    return tuple(kept), filtered


def _keep_event(event, duration):
    energy = _event_energy(event)
    return 0.0 <= event.time_s < duration and energy != 0.0


def _event_energy(event):
    energy = event.energy_j
    if not math.isfinite(energy) or energy < 0.0:
        raise GroupObjectError("A group event needs finite non-negative energy")
    return energy


def _interval(members, holds, spans, events, loads, friction,
              preloads, start, end):
    active = tuple(
        hold for hold, rows in zip(holds, spans)
        if any(span_start <= start and end <= span_end
               for span_start, span_end in rows)
    )
    selected = tuple(event for event in events if start <= event.time_s < end)
    if not selected:
        return None
    records = tuple(_record(event) for event in selected)
    measured = _for_event(preloads, selected[0].time_s)
    plan = compile_group_plan(
        members, active, records, loads, friction=friction,
        preloads=measured)
    return CompiledGroupInterval(start, end, plan, selected)


def _checked_preloads(preloads):
    values = tuple(preloads)
    if not all(isinstance(item, MeasuredContactPreload) for item in values):
        raise TypeError("preloads must contain MeasuredContactPreload values")
    return values


def _for_event(preloads, event_time_s):
    if not preloads:
        return ()
    latest = _latest_preloads(preloads, event_time_s)
    if not latest:
        raise GroupObjectError("No measured pre-load precedes the event")
    return tuple(latest[key] for key in sorted(latest))


def _latest_preloads(preloads, event_time_s):
    latest = {}
    for item in _preceding(preloads, event_time_s):
        key = tuple(sorted(item.pair))
        if _newer(item, latest.get(key)):
            latest[key] = item
    return latest


def _preceding(preloads, event_time_s):
    return tuple(item for item in preloads
                 if item.window_end_s <= event_time_s + 1.0e-12)


def _newer(item, previous):
    return previous is None or item.window_end_s > previous.window_end_s


def _record(event):
    contact = event.contact
    if contact is None:
        raise GroupObjectError("Every authored group event needs a contact")
    if contact.time_s != event.time_s:
        raise GroupObjectError("Event and contact times must agree")
    return contact


def _diagnostics(intervals, events, filtered):
    sliding = tuple(sorted({
        name for item in intervals
        for name in item.plan.diagnostics.sliding_groups
    }))
    return GroupTimelineDiagnostics(
        len(intervals), sum(len(item.plan.groups) for item in intervals),
        len(events), filtered, sliding,
    )
