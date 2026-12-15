"""Attribute automatic strikes to active holds or isolated event graphs."""
from __future__ import annotations

from dataclasses import replace
from itertools import product
import math

from .components import object_of
from .compose import (
    _check_contact_geometry, _placed, _support_port, support_position,
)
from .model import ContactGeometryError, GroupObjectError

_POSITION_TOLERANCE_M = 1.0e-9
_NEIGHBOUR_OFFSETS = tuple(product((-1, 0, 1), repeat=3))


def attribute_events(events, holds, objects, measured):
    """Keep hold geometry only for strikes that name the same physical contact.

    Event positions are group-space positions at this boundary. A different
    port alias may name the same contact only when its position agrees with
    the active hold's measured position, or its placed ported-face position
    when no measurement is available. An unmatched strike stays intact and
    compiles without the interval's sustained contacts only when its active
    hold geometry is invalid. Valid holds remain even for an unmatched strike.
    Single-valued exact port pairs and tolerance-sized spatial cells keep
    attribution linear in the number of active holds and events; ambiguous
    duplicates fail early.
    """
    values = tuple(events)
    positions = _measured_positions(measured)
    members = {member.id: member for member in objects}
    holds = _geometric_holds(holds, members)
    measured = _measured_for_holds(measured, holds)
    index = _hold_index(holds, members, positions)
    attributed = []
    for event in values:
        attributed.append(_attribute_event(event, index))
    return tuple(attributed), holds, measured


def _attribute_event(event, index):
    hold = _matching_hold(event, index)
    if hold is None:
        return event
    return _rebind(event, hold)


def _geometric_holds(holds, members):
    return tuple(hold for hold in holds
                 if _hold_geometry_valid(hold, members))


def _hold_geometry_valid(hold, members):
    try:
        member_a = members[object_of(hold.port_a)]
        member_b = members[object_of(hold.port_b)]
        face_a = _support_port(member_a, hold.port_a)
        face_b = _support_port(member_b, hold.port_b)
        _check_contact_geometry(member_a, face_a, member_b, face_b,
                                _placed(member_b, face_b), hold.normal)
    except ContactGeometryError:
        return False
    return True


def _measured_for_holds(measured, holds):
    pairs = {_port_pair(hold) for hold in holds}
    return tuple(item for item in measured if _port_pair(item) in pairs)


def _hold_index(holds, members, positions):
    ports, cells = {}, {}
    for hold in holds:
        _store(ports, _port_pair(hold), hold, "active hold port")
        target = _hold_position(hold, members, positions)
        key = (_member_pair(hold), _cell(target))
        _store(cells, key, (hold, target), "active hold position")
    return ports, cells


def _store(table, key, value, role):
    if key in table:
        raise GroupObjectError(f"More than one {role} at {key!r}")
    table[key] = value


def _member_pair(contact):
    return tuple(sorted((object_of(contact.port_a),
                         object_of(contact.port_b))))


def _measured_positions(measured):
    return {tuple(sorted((item.port_a, item.port_b))): item.position_m
            for item in measured}


def _matching_hold(event, index):
    contact = event.contact
    ports, cells = index
    exact = ports.get(_port_pair(contact))
    if exact is not None:
        return exact
    if event.position_m is None:
        return None
    return _position_match(cells, _member_pair(contact), event.position_m)


def _position_match(cells, member_pair, position):
    nearby = _nearby(cells, member_pair, position)
    matches = (hold for hold, target in nearby
               if _close(position, target))
    return _unique_iterator(matches, "active hold at the event position")


def _port_pair(contact):
    return tuple(sorted((contact.port_a, contact.port_b)))


def _hold_position(hold, members, positions):
    target = positions.get(_port_pair(hold))
    if target is None:
        return support_position(members[object_of(hold.port_b)], hold.port_b)
    return target


def _cell(position):
    return tuple(math.floor(value / _POSITION_TOLERANCE_M)
                 for value in position)


def _nearby(cells, member_pair, position):
    origin = _cell(position)
    for offset in _NEIGHBOUR_OFFSETS:
        key = (member_pair, tuple(a + b for a, b in zip(origin, offset)))
        row = cells.get(key)
        if row is not None:
            yield row


def _close(first, second):
    return math.dist(first, second) <= _POSITION_TOLERANCE_M


def _unique_iterator(rows, role):
    found = None
    for row in rows:
        if found is not None:
            raise GroupObjectError(
                f"An event matches more than one {role}")
        found = row
    return found


def _rebind(event, hold):
    contact = event.contact
    reversed_pair = (
        object_of(contact.port_a) == object_of(hold.port_b)
        and object_of(contact.port_b) == object_of(hold.port_a))
    normal = contact.normal
    if reversed_pair and normal is not None:
        normal = tuple(-value for value in normal)
    record = replace(
        contact, port_a=hold.port_a, port_b=hold.port_b, normal=normal)
    return replace(event, contact=record)
