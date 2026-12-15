"""Automatic-contact group records use each render window's local clock."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.automatic_contact_window_clock import (
    clip_hold, local_holds, shift_events,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.core.observation import DiscreteStrikeEvent


def _hold(time_s, duration):
    return ContactRecord.sustained(
        time_s, duration, 10.0, port_a="A.p", port_b="B.p",
        normal=(0.0, 0.0, -1.0), source="automatic")


def test_absolute_hold_is_clipped_into_window_local_time():
    absolute = _hold(12.933333333333334, 0.033333333333333215)
    hold = clip_hold(absolute, 7.0, 10.0)
    assert hold.time_s == 0.0
    assert hold.intervals[0].start_s == pytest.approx(2.933333333333334)
    assert hold.intervals[0].duration_s == pytest.approx(0.033333333333333215)


def test_hold_crossing_window_start_is_clipped_and_outside_hold_dropped():
    absolute = (_hold(9.9, 1.0), _hold(20.0, 1.0))
    holds = local_holds(absolute, 7.0, 10.0)
    assert len(holds) == 1
    assert holds[0].intervals[0].start_s == 0.0
    assert holds[0].intervals[0].duration_s == pytest.approx(0.9)


def test_event_shift_includes_nested_contact_time():
    contact = ContactRecord(
        2.0, "A.p", "B.p", (0.0, 0.0, -1.0), impulse_ns=0.1,
        duration_s=0.001, peak_force_n=100.0)
    event = DiscreteStrikeEvent(2.0, 0.01, contact=contact)
    shifted = shift_events((event,), -1.0)[0]
    assert shifted.time_s == 1.0
    assert shifted.contact.time_s == 1.0
