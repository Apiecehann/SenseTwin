"""A contact record names its ports and resolves to one signed port row."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
    ContactRecordError,
    LoadInterval,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.port_signal import (
    contact_row,
)

_INTERVALS = ((0.0, 0.0035, 19.53, 2.45e-6),
              (0.00417, 0.005, 14.14, 2.45e-6))


def _two_face_spec() -> AssemblySpec:
    """One point on a thin plate, ported on each of its two faces."""
    point = (0.1, 0.05, 0.0)
    ports = (
        PortSpec("top", "point", position=point, normal=(0.0, 0.0, 1.0)),
        PortSpec("bottom", "point", position=point, normal=(0.0, 0.0, -1.0)),
    )
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.3, 0.2, 0.004),
        boundary="free", thickness_m=0.004, ports=ports,
    )
    return AssemblySpec(
        (element,), (), contact_ports=("plate.top", "plate.bottom"),
    )


def test_a_telemetry_contact_projects_its_measured_load():
    record = ContactRecord(
        time_s=0.5, impulse_ns=0.0684, duration_s=0.0035, peak_force_n=37.25,
    )
    assert record.measured_load == (0.0684, 0.0035, 37.25)
    assert record.load_intervals == ()
    assert record.is_measured


def test_a_hold_still_carries_its_intervals():
    record = ContactRecord(time_s=0.5, intervals=_INTERVALS, kind="hold")
    assert record.measured_load is None
    assert record.load_intervals == _INTERVALS
    assert not record.is_measured


def test_the_intervals_are_typed_and_ordered():
    record = ContactRecord(time_s=0.5, intervals=_INTERVALS, kind="hold")
    assert isinstance(record.intervals[0], LoadInterval)
    assert record.intervals[1].start_s == pytest.approx(0.00417)


def test_a_partial_force_summary_is_rejected():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, impulse_ns=0.01)


def test_a_non_unit_normal_is_rejected():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, port_b="plate.top", normal=(0.0, 0.0, 2.0))


def test_a_direction_without_a_port_is_rejected():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, normal=(0.0, 0.0, -1.0))


def test_load_intervals_out_of_order_are_rejected():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, intervals=_INTERVALS[::-1], kind="hold")


def test_a_negative_interval_is_rejected():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, intervals=((-0.001, 0.002, 1.0, 0.0),),
                      kind="hold")


def test_a_negative_time_is_rejected():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=-0.1)


def test_the_strike_event_views_its_contact():
    record = ContactRecord(
        time_s=0.005, port_b="plate.top", normal=(0.0, 0.0, -1.0),
        impulse_ns=0.01, duration_s=0.002, peak_force_n=5.0,
    )
    event = DiscreteStrikeEvent(0.005, 0.001, contact=record)
    assert event.measured_load == (0.01, 0.002, 5.0)
    assert event.load_intervals == ()
    assert event.port_id == "plate.top"


def test_a_strike_without_a_contact_has_no_port():
    event = DiscreteStrikeEvent(0.005, 0.001)
    assert event.measured_load is None
    assert event.load_intervals == ()
    assert event.port_id == ""


def test_a_compressive_contact_drives_the_top_face_positively():
    compiled = compile_assembly(_two_face_spec())
    record = ContactRecord(
        time_s=0.0, port_b="plate.top", normal=(0.0, 0.0, -1.0),
    )
    row, sign = contact_row(compiled, record)
    assert row == compiled.port_rows["plate.top"]
    assert sign == pytest.approx(1.0)


def test_the_same_force_pulls_the_opposite_face():
    compiled = compile_assembly(_two_face_spec())
    record = ContactRecord(
        time_s=0.0, port_b="plate.bottom", normal=(0.0, 0.0, -1.0),
    )
    row, sign = contact_row(compiled, record)
    assert row == compiled.port_rows["plate.bottom"]
    assert row != compiled.port_rows["plate.top"]
    assert sign == pytest.approx(-1.0)


def test_a_contact_off_the_face_normal_is_rejected():
    compiled = compile_assembly(_two_face_spec())
    record = ContactRecord(
        time_s=0.0, port_b="plate.top", normal=(0.0, 1.0, 0.0),
    )
    with pytest.raises(AssemblySpecError):
        contact_row(compiled, record)


def test_a_contact_without_a_direction_is_rejected():
    compiled = compile_assembly(_two_face_spec())
    record = ContactRecord(time_s=0.0, port_b="plate.top")
    with pytest.raises(AssemblySpecError):
        contact_row(compiled, record)


def test_an_unknown_port_is_rejected():
    compiled = compile_assembly(_two_face_spec())
    record = ContactRecord(
        time_s=0.0, port_b="plate.side", normal=(0.0, 0.0, -1.0),
    )
    with pytest.raises(AssemblySpecError):
        contact_row(compiled, record)
