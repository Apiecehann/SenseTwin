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
from .event_attribution import attribute_events
from .evidence import event_evidence
from .external import active_supports
from .frames import event_objects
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
    unevaluated_statics_groups: tuple[str, ...] = ()
    max_force_residual_n: float = 0.0
    max_moment_residual_nm: float = 0.0


@dataclass(frozen=True)
class CompiledGroupTimeline:
    """Every event-bearing interval of one authored group observation."""

    objects: tuple
    intervals: tuple[CompiledGroupInterval, ...]
    events: tuple[DiscreteStrikeEvent, ...]
    diagnostics: GroupTimelineDiagnostics


def compile_group_timeline(objects, holds, events, duration_s, loads=(), *,
                           friction: float = 0.0,
                           preloads=(), object_frames=(), supports=(),
                            support_preloads=(),
                            auto_measured=False,
                            validate_geometry=True,
                            tangential_contact=()) -> CompiledGroupTimeline:
    """Compile the contact sets that sustained records define over time."""
    members = tuple(objects)
    records = tuple(holds)
    strikes = tuple(events)
    measured = _checked_preloads(preloads)
    duration = _duration(duration_s)
    spans = _hold_spans(records, duration)
    kept, filtered = _renderable_events(strikes, duration)
    boundaries = _boundaries(
        spans, supports, duration, kept if measured or auto_measured else ())
    intervals = tuple(
        item for start, end in zip(boundaries, boundaries[1:])
        if (item := _interval(
            members, records, spans, kept, loads, friction, measured,
            object_frames, supports, support_preloads, auto_measured,
            validate_geometry, tangential_contact, start, end)) is not None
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


def _boundaries(spans, supports, duration, events=()):
    points = {0.0, duration}
    for rows in spans:
        for start, end in rows:
            points.update((start, end))
    _support_boundaries(points, supports)
    points.update(event.time_s for event in events)
    return tuple(sorted(point for point in points if 0.0 <= point <= duration))


def _support_boundaries(points, supports) -> None:
    for support in supports:
        for row in support.intervals:
            start = support.time_s + row.start_s
            points.update((start, start + row.duration_s))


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
    prescribed = getattr(event, "measured_load", None) is not None
    return 0.0 <= event.time_s < duration and (prescribed or energy != 0.)


def _event_energy(event):
    energy = event.energy_j
    if not math.isfinite(energy) or energy < 0.0:
        raise GroupObjectError("A group event needs finite non-negative energy")
    return energy


def _interval(members, holds, spans, events, loads, friction,
               preloads, object_frames, supports, support_preloads, auto,
               validate_geometry, tangential_contact, start, end):
    active = _active_holds(holds, spans, start, end)
    selected = tuple(event for event in events if start <= event.time_s < end)
    if not selected:
        return None
    event_time = selected[0].time_s
    placed = event_objects(object_frames, members, event_time,
                           auto_measured=auto)
    active_support = active_supports(supports, start, end)
    measured, external = event_evidence(
        preloads, support_preloads, event_time, holds, spans, active,
        active_support, start, end, auto,
    )
    if auto:
        selected, active, measured = attribute_events(
            selected, active, placed, measured)
    event_records = tuple(_record(event) for event in selected)
    plan = compile_group_plan(
        placed, active, event_records, loads, friction=friction,
        preloads=measured, supports=active_support,
        support_preloads=external, auto_measured=auto,
        tangential_contact=tangential_contact,
        validate_geometry=validate_geometry,
    )
    return CompiledGroupInterval(start, end, plan, selected)


def _active_holds(holds, spans, start, end):
    return tuple(
        hold for hold, rows in zip(holds, spans)
        if any(span_start <= start and end <= span_end
               for span_start, span_end in rows)
    )


def _checked_preloads(preloads):
    values = tuple(preloads)
    if not all(isinstance(item, MeasuredContactPreload) for item in values):
        raise TypeError("preloads must contain MeasuredContactPreload values")
    return values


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
    unevaluated = tuple(sorted({
        name for item in intervals
        for name in item.plan.diagnostics.unevaluated_statics_groups
    }))
    force = max((
        item.plan.diagnostics.max_force_residual_n for item in intervals
    ), default=0.0)
    moment = max((
        item.plan.diagnostics.max_moment_residual_nm for item in intervals
    ), default=0.0)
    return GroupTimelineDiagnostics(
        len(intervals), sum(len(item.plan.groups) for item in intervals),
        len(events), filtered, sliding, unevaluated, force, moment,
    )
