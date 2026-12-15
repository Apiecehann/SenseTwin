"""Automatic strike ownership across hold aliases and time boundaries."""
from dataclasses import replace

import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObjectError,
    GroupObjectFrame,
    compile_group_timeline,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    event_attribution,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.event_attribution import (
    attribute_events,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.timeline import (
    _active_holds,
)


def _objects(points=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
             block_position=(0.0, 0.0, 0.0)):
    bench = cases.member("bench", cases.plate_scene(points=points))
    block = cases.member("A", position=block_position)
    return bench, block


def _hold(port="bench.plate.p1", *, start=0.0, end=0.1):
    return cases.hold(port, "A.block.p0", time_s=start,
                      duration_s=end - start)


def _event(port="bench.plate.p0", *, time=0.01, position=(0.0, 0.0, 0.0)):
    contact = cases.strike(port, "A.block.p0", time)
    return DiscreteStrikeEvent(
        time, 3.961657723984069e-7, v_impact_m_s=0.0014291090562175625,
        position_m=position, contact=contact)


def _preload(hold, *, position=(0.0, 0.0, 0.0), end=0.01):
    duration = 0.001
    normal = (0.0, 0.0, -1.0)
    impulse = tuple(value * duration for value in normal)
    return MeasuredContactPreload(
        hold.port_a, hold.port_b, position, normal, impulse,
        (0.0, 0.0, 0.0), duration, end - duration, end,
    )


def _compile(objects, holds, events, preloads=()):
    frames = tuple(GroupObjectFrame(event.time_s, objects)
                   for event in events)
    return compile_group_timeline(
        objects, holds, events, 0.2, preloads=preloads,
        object_frames=frames, auto_measured=True,
    )


def test_alias_at_same_position_uses_active_hold_geometry():
    objects = _objects()
    hold, event = _hold(), _event()
    timeline = _compile(objects, (hold,), (event,), (_preload(hold),))
    interval = timeline.intervals[0]
    contact = interval.plan.events[0]
    assert (contact.port_a, contact.port_b) == (
        "bench.plate.p1", "A.block.p0")
    assert interval.events[0].contact == contact
    assert interval.plan.groups[0].group.contacts[0].port_a == (
        "bench.plate.p1")
    assert event.contact.port_a == "bench.plate.p0"
    assert interval.events[0].energy_j == event.energy_j
    assert interval.events[0].v_impact_m_s == event.v_impact_m_s


def test_unmatched_strike_keeps_valid_hold_geometry():
    objects = _objects(points=((0.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
                       block_position=(0.1, 0.0, 0.0))
    hold, event = _hold(), _event()
    timeline = _compile(objects, (hold,), (event,), (
        _preload(hold, position=(0.1, 0.0, 0.0)),))
    interval = timeline.intervals[0]
    assert len(interval.plan.groups) == 1
    assert interval.plan.groups[0].group.contacts[0].port_a == (
        "bench.plate.p1")
    assert interval.plan.events == (event.contact,)
    assert interval.events == (event,)
    assert len(interval.plan.routed) == 1
    assert interval.events[0].energy_j == event.energy_j
    assert interval.events[0].v_impact_m_s == event.v_impact_m_s


def test_reversed_alias_rebinds_equivalent_force_direction():
    objects = _objects()
    hold = _hold()
    event = _event(port="A.block.p0")
    event = replace(event, contact=replace(
        event.contact, port_a="A.block.p0", port_b="bench.plate.p0"))
    attributed, _, _ = attribute_events((event,), (hold,), objects, ())
    contact = attributed[0].contact
    assert (contact.port_a, contact.port_b) == (
        hold.port_a, hold.port_b)
    assert contact.normal == pytest.approx((0.0, 0.0, 1.0))


def test_measured_hold_position_owns_alias_attribution():
    objects = _objects()
    hold = _hold()
    event = _event(position=(0.01, 0.0, 0.0))
    measured = _preload(hold, position=(0.01, 0.0, 0.0))
    attributed, holds, evidence = attribute_events(
        (event,), (hold,), objects, (measured,))
    assert attributed[0].contact.port_a == hold.port_a
    assert holds == (hold,)
    assert evidence == (measured,)


@pytest.mark.parametrize("offset,matched", [
    (0.9e-9, True),
    (1.1e-9, False),
])
def test_spatial_hash_checks_neighbour_cells_and_tolerance(offset, matched):
    objects = _objects()
    hold = _hold()
    event = _event(position=(0.5e-9 + offset, 0.0, 0.0))
    measured = _preload(hold, position=(0.5e-9, 0.0, 0.0))
    attributed, holds, evidence = attribute_events(
        (event,), (hold,), objects, (measured,))
    assert (attributed[0].contact.port_a == hold.port_a) is matched
    assert holds == (hold,)
    assert evidence == (measured,)


def test_duplicate_exact_port_pair_is_rejected_before_event_matching():
    objects = _objects()
    hold = _hold()
    with pytest.raises(GroupObjectError, match="active hold port"):
        attribute_events((_event(),), (hold, hold), objects, ())


def test_duplicate_spatial_cell_is_rejected_before_event_matching():
    objects = _objects(points=((0.0, 0.0, 0.0),) * 3)
    holds = (_hold(port="bench.plate.p1"), _hold(port="bench.plate.p2"))
    with pytest.raises(GroupObjectError, match="active hold position"):
        attribute_events((_event(),), holds, objects, ())


def test_hold_end_is_half_open_and_keeps_strike_standalone():
    objects = _objects()
    hold = _hold()
    event = _event(time=0.1)
    timeline = _compile(objects, (hold,), (event,), (
        _preload(hold, end=0.1),))
    interval = timeline.intervals[0]
    assert len(interval.plan.groups) == 2
    assert interval.events == (event,)


def test_hold_start_attribution_uses_half_open_active_set():
    objects = _objects()
    hold = _hold(start=0.01, end=0.1)
    event = _event(time=0.01)
    spans = (((0.01, 0.1),),)
    active = _active_holds((hold,), spans, 0.01, 0.02)
    attributed, holds, _ = attribute_events((event,), active, objects, ())
    assert holds == (hold,)
    assert attributed[0].contact.port_a == hold.port_a
    assert _active_holds((hold,), spans, 0.1, 0.11) == ()


def test_no_hold_keeps_original_standalone_strike():
    objects = _objects()
    event = _event()
    timeline = _compile(objects, (), (event,))
    interval = timeline.intervals[0]
    assert len(interval.plan.groups) == 2
    assert interval.plan.events == (event.contact,)
    assert interval.events == (event,)


def test_invalid_hold_geometry_isolates_event_without_faces_bypass():
    objects = _objects(points=((0.0, 0.0, 0.0), (0.1, 0.0, 0.0)))
    hold, event = _hold(), _event()
    timeline = _compile(objects, (hold,), (event,), (
        _preload(hold, position=(0.1, 0.0, 0.0)),))
    interval = timeline.intervals[0]
    assert len(interval.plan.groups) == 2
    assert all(not group.group.contacts for group in interval.plan.groups)
    assert interval.plan.events == (event.contact,)
    assert interval.events == (event,)


def test_invalid_exact_hold_geometry_also_isolates_event():
    objects = _objects(block_position=(0.1, 0.0, 0.0))
    hold, event = _hold(port="bench.plate.p0"), _event()
    timeline = _compile(objects, (hold,), (event,), (
        _preload(hold, position=(0.1, 0.0, 0.0)),))
    interval = timeline.intervals[0]
    assert len(interval.plan.groups) == 2
    assert interval.events == (event,)


def test_many_aliases_use_indexed_expected_linear_attribution(monkeypatch):
    count = 256
    points = tuple((index * 1.0e-6, 0.0, 0.0)
                   for index in range(2 * count))
    objects = _objects(points=points)
    holds = tuple(cases.hold(
        "A.block.p0", f"bench.plate.p{index}") for index in range(count))
    events = tuple(_event(
        port=f"bench.plate.p{count + index}",
        position=(index * 1.0e-6, 0.0, 0.0)) for index in range(count))
    position_calls = []
    nearby_rows = []
    original_position = event_attribution._hold_position
    original_nearby = event_attribution._nearby

    def counted_position(*args):
        position_calls.append(args[0])
        return original_position(*args)

    def counted_nearby(*args):
        for row in original_nearby(*args):
            nearby_rows.append(row)
            yield row

    monkeypatch.setattr(event_attribution, "_hold_position", counted_position)
    monkeypatch.setattr(event_attribution, "_nearby", counted_nearby)
    monkeypatch.setattr(
        event_attribution, "_hold_geometry_valid", lambda *args: True)
    attributed, kept, evidence = attribute_events(
        events, holds, objects, ())
    assert len(position_calls) == count
    assert len(nearby_rows) == count
    assert tuple(event.contact.port_b for event in attributed) == tuple(
        hold.port_b for hold in holds)
    assert kept == holds
    assert evidence == ()
