"""Regression coverage for automatic evidence selection and validation."""
from __future__ import annotations

import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
    MeasuredSupportPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import LoadInterval
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    ExternalSupportRecord,
    GroupObjectError,
    GroupObjectFrame,
    compile_group_plan,
    compile_group_timeline,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.external import (
    _validate_port_kind,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.statics import (
    GroupStaticsError,
)


def _inputs():
    objects = (cases.member("bench", cases.plate_scene()), cases.member("A"))
    hold = cases.hold("bench.plate.p0", "A.block.p0", duration_s=0.1)
    return objects, hold


def _event(time_s):
    contact = cases.strike("bench.plate.p0", "A.block.p0", time_s)
    return DiscreteStrikeEvent(time_s, 0.001, contact=contact)


def _preload(load, start):
    return MeasuredContactPreload(
        "bench.plate.p0", "A.block.p0", (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0), (0.0, 0.0, -load * 0.001),
        (0.0, 0.0, 0.0), 0.001, start, start + 0.001,
    )


def _support_preload(load, start):
    return MeasuredSupportPreload(
        "A.block.p0", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        (0.0, 0.0, load * 0.001), (0.0, 0.0, 0.0),
        0.001, start, start + 0.001,
    )


def _support(start, end):
    return ExternalSupportRecord(
        start, "A.block.p0", (0.0, 0.0, 1.0), 0.02, 1,
        (LoadInterval(0.0, end - start, 1.0, 0.0),),
    )


def _frames(objects, *times):
    return tuple(GroupObjectFrame(time, objects) for time in times)


def test_later_event_uses_latest_internal_window():
    objects, hold = _inputs()
    events = (_event(0.01), _event(0.03))
    timeline = compile_group_timeline(
        objects, (hold,), events, 0.1,
        preloads=(_preload(2.0, 0.009), _preload(7.0, 0.029)),
        object_frames=_frames(objects, 0.01, 0.03), auto_measured=True,
    )
    loads = [item.plan.groups[0].group.contacts[0].load_n
             for item in timeline.intervals]
    assert loads == pytest.approx((2.0, 7.0))


def test_later_event_uses_latest_support_window():
    objects = (cases.member("A"),)
    events = tuple(
        DiscreteStrikeEvent(time, 0.001, contact=cases.strike(
            "A.block.p0", "A.block.p0", time))
        for time in (0.01, 0.03)
    )
    timeline = compile_group_timeline(
        objects, (), events, 0.1, supports=(_support(0.0, 0.1),),
        support_preloads=(_support_preload(2.0, 0.009),
                          _support_preload(7.0, 0.029)),
        object_frames=_frames(objects, 0.01, 0.03), auto_measured=True,
    )
    loads = [item.plan.groups[0].group.supports[0].load_n
             for item in timeline.intervals]
    assert loads == pytest.approx((2.0, 7.0))


def test_prior_episode_internal_window_is_rejected():
    objects, _ = _inputs()
    hold = cases.hold("bench.plate.p0", "A.block.p0", duration_s=0.02)
    later = cases.hold("bench.plate.p0", "A.block.p0",
                       time_s=0.04, duration_s=0.06)
    with pytest.raises(GroupObjectError, match="outside its active hold"):
        compile_group_timeline(
            objects, (hold, later), (_event(0.05),), 0.1,
            preloads=(_preload(7.0, 0.009),),
            object_frames=_frames(objects, 0.05), auto_measured=True,
        )


def test_prior_episode_support_window_is_rejected():
    objects = (cases.member("A"),)
    event = DiscreteStrikeEvent(
        0.05, 0.001, contact=cases.strike("A.block.p0", "A.block.p0", 0.05))
    with pytest.raises(GroupObjectError, match="outside its active external"):
        compile_group_timeline(
            objects, (), (event,), 0.1, supports=(_support(0.04, 0.1),),
            support_preloads=(_support_preload(7.0, 0.009),),
            object_frames=_frames(objects, 0.05), auto_measured=True,
        )


def test_measured_internal_position_must_match_authored_contact():
    objects, hold = _inputs()
    measured = MeasuredContactPreload(
        "bench.plate.p0", "A.block.p0", (0.01, 0.0, 0.0),
        (0.0, 0.0, -1.0), (0.0, 0.0, -0.007),
        (0.0, 0.0, 0.0), 0.001, 0.009, 0.01,
    )
    with pytest.raises(GroupStaticsError, match="position differs"):
        compile_group_plan(
            objects, (hold,), preloads=(measured,), auto_measured=True)


@pytest.mark.parametrize("shape", ["box", 1.5, True])
def test_external_shape_must_be_int_or_none(shape):
    with pytest.raises(GroupObjectError, match="external shape"):
        ExternalSupportRecord(
            0.0, "A.block.p0", (0.0, 0.0, 1.0), 0.02, shape,
            (LoadInterval(0.0, 0.1, 1.0, 0.0),),
        )


def test_missing_external_element_raises_group_error():
    with pytest.raises(GroupObjectError, match="Unknown external support"):
        _validate_port_kind(cases.member("A"), "A.missing.p0")
