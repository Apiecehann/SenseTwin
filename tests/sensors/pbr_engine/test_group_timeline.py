"""Sustained-contact spans define the authored group timeline."""
from __future__ import annotations

from dataclasses import replace

import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObjectError, GroupObjectFrame,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.timeline import (
    compile_group_timeline,
)
from test_group_plan import measured_preloads


def _hold(support, ported, start, end):
    return ContactRecord.sustained(
        start, end - start, 1.0, port_a=support, port_b=ported)


def _event(port_a, port_b, time_s, energy=0.001):
    contact = ContactRecord(
        time_s=time_s, port_a=port_a, port_b=port_b,
        normal=(0.0, 0.0, -1.0))
    return DiscreteStrikeEvent(
        time_s, energy, v_impact_m_s=0.5, contact=contact)


def _timeline_inputs():
    objects = cases.chain_objects()
    holds = (
        _hold("B.block.p0", "A.block.p0", 0.0, 0.05),
        _hold("C.block.p0", "B.block.p1", 0.05, 0.10),
    )
    events = (
        _event("B.block.p0", "A.block.p0", 0.02),
        _event("C.block.p0", "B.block.p1", 0.07),
    )
    return objects, holds, events


def _evidence(objects, holds, events):
    return tuple(
        item for event in events
        for item in measured_preloads(
            objects, holds, start_s=event.time_s - 0.001)
    )


def test_hold_boundaries_create_two_contact_sets():
    objects, holds, events = _timeline_inputs()
    timeline = compile_group_timeline(
        objects, holds, events, 0.12,
        preloads=_evidence(objects, holds, events),
    )
    assert timeline.diagnostics.n_intervals == 2
    assert {group.group.id for item in timeline.intervals
            for group in item.plan.groups} == {"A+B", "A", "B+C", "C"}
    assert [item.events[0].time_s for item in timeline.intervals] == [
        0.02, 0.07,
    ]


def test_an_event_on_the_boundary_belongs_to_the_new_interval():
    objects, holds, _ = _timeline_inputs()
    boundary = _event("C.block.p0", "B.block.p1", 0.05)
    timeline = compile_group_timeline(
        objects, holds, (boundary,), 0.12,
        preloads=_evidence(objects, holds, (boundary,)),
    )
    assert len(timeline.intervals) == 1
    assert timeline.intervals[0].start_s == 0.05
    assert timeline.intervals[0].events == (boundary,)


def test_events_outside_the_clip_are_counted_and_filtered():
    objects, holds, events = _timeline_inputs()
    outside = _event("C.block.p0", "B.block.p1", 0.12)
    timeline = compile_group_timeline(
        objects, holds, events + (outside,), 0.12,
        preloads=_evidence(objects, holds, events),
    )
    assert timeline.diagnostics.n_events == 2
    assert timeline.diagnostics.filtered_events == 1


def test_a_hold_outside_the_clip_is_rejected():
    objects, _, events = _timeline_inputs()
    holds = (_hold("B.block.p0", "A.block.p0", 0.0, 0.2),)
    with pytest.raises(GroupObjectError, match="inside"):
        compile_group_timeline(objects, holds, events, 0.12)


def test_event_and_contact_times_must_agree():
    objects, holds, events = _timeline_inputs()
    mismatched = DiscreteStrikeEvent(
        0.02, 0.001, v_impact_m_s=0.5,
        contact=ContactRecord(
            time_s=0.03, port_a="B.block.p0", port_b="A.block.p0",
            normal=(0.0, 0.0, -1.0)))
    with pytest.raises(GroupObjectError, match="times"):
        compile_group_timeline(
            objects, holds, (mismatched,), 0.12)


def test_a_timeline_without_events_is_empty_and_silent():
    objects, holds, _ = _timeline_inputs()
    timeline = compile_group_timeline(objects, holds, (), 0.12)
    assert timeline.intervals == ()
    assert timeline.diagnostics.n_events == 0


def test_non_hold_records_are_rejected_before_partitioning():
    objects, _, events = _timeline_inputs()
    with pytest.raises(GroupObjectError, match="sustained"):
        compile_group_timeline(objects, (events[0].contact,), events, 0.12)


def test_authored_strike_keeps_strict_face_normal_validation():
    objects, holds, events = _timeline_inputs()
    event = replace(
        events[0], contact=replace(
            events[0].contact, normal=(0.7071067811865476, 0.0,
                                       -0.7071067811865476)))
    with pytest.raises(GroupObjectError, match="not normal"):
        compile_group_timeline(
            objects, holds, (event,), 0.12,
            preloads=_evidence(objects, holds, (event,)))


def test_measured_strike_can_route_bounded_noncollinear_face_normals():
    objects, holds, events = _timeline_inputs()
    event = replace(
        events[0], contact=replace(
            events[0].contact, normal=(0.7071067811865476, 0.0,
                                       -0.7071067811865476)))
    timeline = compile_group_timeline(
        objects, holds, (event,), 0.12,
        preloads=_evidence(objects, holds, (event,)),
        object_frames=(GroupObjectFrame(event.time_s, objects),),
        auto_measured=True, validate_geometry=False)
    plan = timeline.intervals[0].plan
    assert plan.validate_geometry is False
    assert plan.routed
