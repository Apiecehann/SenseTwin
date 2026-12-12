"""Route each strike to the group and the port rows that answer it.

A strike names the ported body at ``port_b`` and the other face at
``port_a``. When both faces belong to one group, the group answers with the
pair drive: the difference of the two rows, which is the relative motion at
the contact. When the faces are in two groups, each group answers with its
own single-ended drive, and both readings come from the same event so they
stay coherent at the receiver.

The route is the event's own record, not a guess from its time or energy: a
hold changes modes and never travels here, and a record that names one port
is refused because the group will not invent the far end.
"""
from __future__ import annotations

from typing import NamedTuple

from ...core.contact_record import ContactRecord
from ...core.observation import DiscreteStrikeEvent
from ..graph.port_signal import drive_row, pair_rows
from ..graph.spec import AssemblySpecError
from .components import object_of
from .model import GroupObjectError


class RoutedStrike(NamedTuple):
    """One group's answer to one strike: its rows and their signed drives."""

    event: int
    group: str
    rows: tuple[tuple[int, float], ...]


def strike_record(event) -> ContactRecord:
    """The strike record an event carries, checked for the group path."""
    record = _contact_of(event)
    _check_strike(record)
    return record


def route_strikes(events, group_of_object, compiled,
                  validate_geometry: bool = True) -> tuple[RoutedStrike, ...]:
    """Route every strike to the group that owns its port at its time."""
    try:
        return _route_all(events, group_of_object, compiled, validate_geometry)
    except AssemblySpecError as error:
        raise GroupObjectError(str(error)) from error


def _route_all(events, group_of_object, compiled, validate_geometry):
    routed: list[RoutedStrike] = []
    for index, event in enumerate(events):
        record = strike_record(event)
        routed.extend(
            _route(index, record, group_of_object, compiled, validate_geometry)
        )
    return tuple(routed)


def _contact_of(event) -> ContactRecord:
    if isinstance(event, DiscreteStrikeEvent):
        return _event_contact(event)
    return _record_contact(event)


def _event_contact(event) -> ContactRecord:
    if event.contact is None:
        raise GroupObjectError("A strike event states no contact")
    return event.contact


def _record_contact(event) -> ContactRecord:
    if not isinstance(event, ContactRecord):
        raise GroupObjectError("A group routes contact records")
    return event


def _check_strike(record: ContactRecord) -> None:
    if record.kind != "strike":
        raise GroupObjectError(
            f"A {record.kind} record is not a strike and changes no mode"
        )
    if not record.port_a or not record.port_b:
        raise GroupObjectError(
            "A group strike needs both ports; the far end is not invented"
        )


def _route(index: int, record: ContactRecord, group_of_object,
           compiled, validate_geometry) -> tuple[RoutedStrike, ...]:
    group_a = _group_of(group_of_object, record.port_a)
    group_b = _group_of(group_of_object, record.port_b)
    if group_a == group_b:
        return (RoutedStrike(index, group_a,
                             pair_rows(compiled[group_a], record,
                                       validate_geometry)),)
    return (
        RoutedStrike(index, group_a,
                     (drive_row(compiled[group_a], record,
                                record.port_a, validate_geometry),)),
        RoutedStrike(index, group_b,
                     (drive_row(compiled[group_b], record,
                                record.port_b, validate_geometry),)),
    )


def _group_of(group_of_object, ref: str) -> str:
    group = group_of_object.get(object_of(ref))
    if group is None:
        raise GroupObjectError(
            f"Strike port {ref!r} names no group member"
        )
    return group
