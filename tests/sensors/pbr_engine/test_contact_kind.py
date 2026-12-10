"""A contact record declares its kind, and its payload cannot contradict it."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
    ContactRecordError,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)

_SPAN = (0.0, 0.004, 19.5, 2.45e-6)


def test_a_strike_states_one_impulse():
    record = ContactRecord.measured(0.5, (0.0684, 0.0035, 37.25))
    assert record.kind == "strike"
    assert not record.is_sustained
    assert record.measured_load == (0.0684, 0.0035, 37.25)


def test_a_sustained_contact_is_a_hold():
    record = ContactRecord.sustained(0.5, 0.004, 19.5)
    assert record.kind == "hold"
    assert record.is_sustained
    assert record.measured_load is None
    assert record.load_intervals == ((0.0, 0.004, 19.5, 0.0),)


def test_a_sustained_contact_keeps_its_seat_compliance():
    record = ContactRecord.sustained(0.5, 0.004, 19.5, 2.45e-6)
    assert record.load_intervals == ((0.0, 0.004, 19.5, 2.45e-6),)


def test_a_strike_carries_no_force_history():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, intervals=(_SPAN,), kind="strike")


def test_a_hold_carries_no_impulse():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, intervals=(_SPAN,), kind="hold",
                      impulse_ns=0.01, duration_s=0.004, peak_force_n=2.5)


def test_a_hold_without_a_span_is_rejected():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, kind="hold")


def test_a_hold_span_of_no_length_is_rejected():
    with pytest.raises(ContactRecordError):
        ContactRecord.sustained(0.5, 0.0, 19.5)


def test_a_measurement_names_no_port():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, port_b="plate.top",
                      normal=(0.0, 0.0, -1.0), kind="measurement")


def test_a_measurement_states_no_event():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, impulse_ns=0.01, duration_s=0.004,
                      peak_force_n=2.5, kind="measurement")


def test_an_unknown_kind_is_rejected():
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, kind="tap")


def test_a_strike_owns_the_holds_it_leaves_behind():
    hold = ContactRecord.sustained(0.504, 0.004, 19.5, 2.45e-6)
    record = ContactRecord.measured(0.5, (0.0684, 0.0035, 37.25), (hold,))
    assert record.holds == (hold,)
    rows = record.load_intervals
    assert rows[0][0] == pytest.approx(0.004)
    assert rows[0][1:] == (0.004, 19.5, 2.45e-6)


def test_a_hold_owns_no_further_holds():
    hold = ContactRecord.sustained(0.504, 0.004, 19.5)
    with pytest.raises(ContactRecordError):
        ContactRecord(time_s=0.5, intervals=(_SPAN,), kind="hold",
                      holds=(hold,))


def test_a_strike_rejects_a_strike_as_its_hold():
    other = ContactRecord.measured(0.504, (0.01, 0.002, 5.0))
    with pytest.raises(ContactRecordError):
        ContactRecord.measured(0.5, (0.0684, 0.0035, 37.25), (other,))


def test_holds_out_of_order_are_rejected():
    first = ContactRecord.sustained(0.51, 0.004, 19.5)
    second = ContactRecord.sustained(0.504, 0.004, 19.5)
    with pytest.raises(ContactRecordError):
        ContactRecord.measured(0.5, (0.0684, 0.0035, 37.25),
                               (first, second))


def test_the_event_views_project_the_strike_and_its_holds():
    hold = ContactRecord.sustained(0.504, 0.004, 19.5, 2.45e-6)
    record = ContactRecord.measured(0.5, (0.0684, 0.0035, 37.25), (hold,))
    event = DiscreteStrikeEvent(0.5, 0.001, contact=record)
    assert event.measured_load == (0.0684, 0.0035, 37.25)
    assert event.load_intervals[0][0] == pytest.approx(0.004)


def test_a_hold_starting_before_its_strike_reads_from_zero():
    hold = ContactRecord.sustained(0.498, 0.004, 19.5)
    record = ContactRecord.measured(0.5, (0.0684, 0.0035, 37.25), (hold,))
    assert record.load_intervals == ((0.0, 0.004, 19.5, 0.0),)
