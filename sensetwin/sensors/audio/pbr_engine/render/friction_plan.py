"""Compile isolated friction/impact graphs over contact-connected members."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.contact_force import MeasuredContactPreload
from ..core.contact_record import ContactRecord
from ..physics.group.plan import compile_group_plan
from .friction_contact import hold_active, source_tangential_contact
from .friction_geometry import contact_position


def standalone_friction_plan(obs, source, objects, component_cache=None):
    """Freeze the source pair with its own measured normal-load evidence."""
    hold = _source_hold(obs, source)
    objects, holds, _ = connected_objects(
        objects, (hold,), (source.member_a, source.member_b))
    duration = max(source.end_s - source.start_s, 1.0 / 30.0)
    load = max(float(np.max(source.normal_load_n)), 1.0e-9)
    normal = hold.normal
    impulse = tuple(value * load * duration for value in normal)
    preload = MeasuredContactPreload(
        source.port_a, source.port_b, tuple(contact_position(source)[0]),
        tuple(normal), impulse, (0.0, 0.0, 0.0), duration,
        source.start_s, source.start_s + duration,
        source="automatic_friction",
    )
    return compile_group_plan(
        objects, holds, loads=(), friction=obs.contact_mu,
        preloads=(preload,), supports=(), support_preloads=(),
        auto_measured=True, validate_geometry=False,
        tangential_contact=source_tangential_contact(obs, source),
        component_cache=component_cache,
    )


def standalone_impact_plan(obs, event):
    """Freeze one measured impact at its recorded event-time member poses."""
    objects = _event_objects(obs, event.time_s)
    hold = _impact_hold(event)
    objects, holds, _ = connected_objects(
        objects, (hold,), _hold_members(hold))
    return compile_group_plan(
        objects, holds, events=(event.contact,), loads=(),
        friction=obs.contact_mu, preloads=(_impact_preload(event, hold),),
        supports=(),
        support_preloads=(), auto_measured=True, validate_geometry=False,
    )


def connected_objects(objects, holds, member_ids):
    """Select only contact components reachable from the named members."""
    selected = set(member_ids)
    indices = _connected_hold_indices(holds, selected)
    scoped = tuple(item for item in objects if item.id in selected)
    active = tuple(hold for index, hold in enumerate(holds)
                   if index in indices)
    return scoped, active, selected


def _connected_hold_indices(holds, selected):
    chosen = set()
    while True:
        reached = {index for index, hold in enumerate(holds)
                   if _touches(hold, selected)}
        added = reached - chosen
        if not added:
            return chosen
        chosen.update(added)
        _add_hold_members(selected, holds, added)


def _touches(hold, selected):
    return bool(selected.intersection(_hold_members(hold)))


def _add_hold_members(selected, holds, indices):
    for index in indices:
        selected.update(_hold_members(holds[index]))


def _hold_members(hold):
    return (hold.port_a.partition(".")[0], hold.port_b.partition(".")[0])


def _impact_hold(event):
    contact = event.contact
    duration = max(contact.duration_s or event.tau_c_s or 1.0 / 30.0,
                   1.0e-12)
    force = contact.peak_force_n or contact.impulse_ns / duration
    return ContactRecord.sustained(
        event.time_s, duration, force, port_a=contact.port_a,
        port_b=contact.port_b, normal=contact.normal, source="automatic")


def _impact_preload(event, hold):
    interval = hold.intervals[0]
    impulse = tuple(value * interval.force_n * interval.duration_s
                    for value in hold.normal)
    return MeasuredContactPreload(
        hold.port_a, hold.port_b, event.position_m or (0.0, 0.0, 0.0),
        hold.normal, impulse, (0.0, 0.0, 0.0), interval.duration_s,
        event.time_s, event.time_s + interval.duration_s,
        source="automatic_friction")


def _event_objects(obs, time_s):
    matches = tuple(frame.objects for frame in obs.group_object_frames
                    if abs(frame.time_s - time_s) <= 1.0e-9)
    if len(matches) != 1:
        raise ValueError(
            "Measured impact needs exactly one event-time group frame")
    return matches[0]


def _source_hold(obs, source):
    pair = {source.port_a, source.port_b}
    for hold in obs.group_holds:
        ports = {hold.port_a, hold.port_b}
        if ports == pair and hold_active(hold, source.start_s):
            return _source_oriented_hold(hold, source)
    return ContactRecord.sustained(
        source.start_s, max(source.end_s - source.start_s, 1.0 / 30.0),
        max(float(np.max(source.normal_load_n)), 1.0e-9),
        port_a=source.port_a, port_b=source.port_b,
        normal=tuple(source.normal[0]), source="automatic_friction",
    )


def _source_oriented_hold(hold, source):
    normal = tuple(source.normal[0]) if hold.normal is None else hold.normal
    if hold.normal is not None and _ports_are_reversed(hold, source):
        normal = tuple(-np.asarray(normal, dtype=float))
    return replace(
        hold, port_a=source.port_a, port_b=source.port_b, normal=normal)


def _ports_are_reversed(hold, source):
    return (source.port_a != source.port_b
            and hold.port_a == source.port_b and hold.port_b == source.port_a)
