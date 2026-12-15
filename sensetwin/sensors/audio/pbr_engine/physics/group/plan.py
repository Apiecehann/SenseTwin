"""The group plan: compile every contact set and route its strikes.

One interval's sustained records become one or more contact sets. Each set
is pre-solved for the loads its contacts carry, composed into a namespaced
assembly, and compiled through the spec-keyed assembly cache: the spec is
the key, so an identical contact set compiles once no matter how many
events land on it.

The plan then routes each strike to the group that owns its port and builds
that group's per-event drive matrix: the pair row when both faces are in
one group, the single-ended rows when they are in two. A group's members
are one connected component, so a member belongs to one group in an
interval and no member needs a second render. Silence stays an answer: a
group whose bank is empty keeps its shape and its zero rows.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ...core.contact_record import ContactRecord
from ..graph.assemble import CompiledAssembly
from ..graph.cache import compile_assembly, compile_assembly_with_components
from .auto_statics import auto_solution, coherent_window
from .components import components, object_of
from .compose import boundary_load, compose_group, contacts
from .diagnostics import GroupDiagnostics, group_diagnostics
from .external import compile_supports
from .model import Group, GroupContact, GroupObjectError
from .routing import RoutedStrike, route_strikes, strike_record
from .statics import AppliedLoad, BodyLoad, ContactPoint, solve_statics
from .tangential import contact_tangential


@dataclass(frozen=True)
class CompiledGroup:
    """One contact set's bank and its per-event drive matrix."""

    group: Group
    compiled: CompiledAssembly
    pickups: np.ndarray


@dataclass(frozen=True)
class CompiledGroupPlan:
    """Every group of one interval, with routing applied."""

    groups: tuple[CompiledGroup, ...]
    events: tuple[ContactRecord, ...]
    routed: tuple[RoutedStrike, ...]
    diagnostics: GroupDiagnostics
    validate_geometry: bool = True


def compile_group_plan(objects, holds=(), events=(), loads=(), *,
                       friction=0.0,
                       validate_geometry: bool = True,
                       preloads=(), supports=(), support_preloads=(),
                       auto_measured=False,
                       tangential_contact=(),
                       component_cache=None) -> CompiledGroupPlan:
    """Compile one interval's contact sets and route its strikes.

    Authored contacts validate their geometry by default. Telemetry callers
    may opt out when their abstract support ports do not meet physically.
    """
    parts = components(objects, holds)
    members = {member.id: member for part in parts for member in part.members}
    applied = _applied_loads(members, loads)
    built = tuple(
        _group(part, applied, friction, validate_geometry, preloads,
               supports, support_preloads, auto_measured, tangential_contact)
        for part in parts
    )
    compiled = {
        group.id: _compile_group(group, component_cache)
        for group in built
    }
    index = _object_groups(parts)
    records = tuple(strike_record(event) for event in events)
    routed = route_strikes(records, index, compiled, validate_geometry)
    pickups = _pickups(compiled, routed, len(records))
    return CompiledGroupPlan(
        tuple(CompiledGroup(group, compiled[group.id], pickups[group.id])
              for group in built),
        records,
        routed,
        group_diagnostics(built, parts, len(records), auto_measured),
        validate_geometry,
    )


def _compile_group(group, component_cache) -> CompiledAssembly:
    spec = compose_group(group)
    if component_cache is None:
        return compile_assembly(spec)
    return compile_assembly_with_components(spec, component_cache)


def _group(part, applied, friction: float, validate_geometry: bool,
           preloads, support_records, support_preloads, auto: bool,
           tangential_contact) -> Group:
    pairs = contacts(part, validate_geometry=validate_geometry)
    weights = _free_body(part)
    loads = tuple(
        item for member in part.members for item in applied.get(member.id, ())
    )
    records, support_rows = _supports_for(
        part, support_records, support_preloads)
    supports = compile_supports(records, support_rows, part.members)
    authored = loads
    loads += _support_loads(support_rows)
    if not auto:
        return _authored_group(part, pairs, weights, loads, friction,
                               preloads, supports, tangential_contact)
    measured = _measured_for(part, preloads)
    evidence = coherent_window(measured + support_rows, math.inf)
    solution = auto_solution(
        _points(pairs), evidence[:len(measured)], weights, authored,
        support_rows, any(_grounded(member) for member in part.members),
        friction, validate_positions=validate_geometry,
    )
    return Group(
        part.id, part.members, _contacts(pairs, solution, tangential_contact),
        loads, solution.slip, solution, supports,
    )


def _supports_for(part, records, preloads):
    members = {member.id for member in part.members}
    active = tuple(item for item in records
                   if object_of(item.port) in members)
    rows = tuple(item for item in preloads
                 if object_of(item.port) in members)
    return active, rows


def _support_loads(rows):
    return tuple(AppliedLoad(item.force_n, item.position_m) for item in rows)


def _authored_group(part, pairs, weights, loads, friction,
                    preloads, supports, tangential_contact) -> Group:
    if not pairs:
        return Group(part.id, part.members, (), loads, supports=supports)
    measured = _measured_for(part, preloads)
    solution = solve_statics(
        _points(pairs), weights, loads, friction=friction,
        measured=measured,
    )
    return Group(
        part.id, part.members, _contacts(pairs, solution, tangential_contact),
        loads, solution.slip, solution, supports,
    )


_GROUND_PATHS = frozenset({"support", "ground", "line_support"})


def _measured_for(part, preloads):
    members = {member.id for member in part.members}
    return tuple(
        item for item in preloads
        if object_of(item.port_a) in members
        and object_of(item.port_b) in members
    )


def _free_body(part) -> tuple:
    """The member weights the group's contacts carry.

    A member that already stands on its own ground path — a table on its
    legs, a fixed fixture — is not part of the free body: its weight is
    balanced outside the group, so it does not pre-load the contacts. Only
    the free members' weights travel through the contacts.
    """
    return tuple(
        BodyLoad(member.weight_n, member.centre_in_group())
        for member in part.members if not _grounded(member)
    )


def _grounded(member) -> bool:
    return member.is_static or any(junction.kind in _GROUND_PATHS
                                   for junction in member.spec.junctions)


def _points(pairs) -> tuple[ContactPoint, ...]:
    return tuple(
        ContactPoint(pair.port_a, pair.port_b, pair.position_m)
        for pair in pairs
    )


def _contacts(pairs, solution, tangential_contact) -> tuple[GroupContact, ...]:
    found: list[GroupContact] = []
    for pair, carried in zip(pairs, solution.contacts):
        if not carried.supporting:
            raise GroupObjectError(
                f"Contact {pair.port_a!r} cannot carry the group's load"
            )
        stiffness, damping = contact_tangential(
            tangential_contact, pair.port_a, pair.port_b)
        found.append(GroupContact(
            pair.port_a, pair.port_b, carried.point.position_m,
            carried.load_n, pair.radius_m,
            pair.line_stiffness_n_m2, pair.kind, stiffness, damping,
        ))
    return tuple(found)


def _applied_loads(members, loads):
    table: dict[str, list] = {}
    for load in loads:
        object_id = object_of(load.port)
        member = members.get(object_id)
        if member is None:
            raise GroupObjectError(
                f"Unknown boundary load port {load.port!r}"
            )
        table.setdefault(object_id, []).append(boundary_load(member, load))
    return table


def _object_groups(parts):
    return {
        member.id: part.id
        for part in parts for member in part.members
    }


def _pickups(compiled, routed, count: int):
    mats = {
        name: np.zeros((count, item.bank.frequency_hz.size))
        for name, item in compiled.items()
    }
    for strike in routed:
        bank = compiled[strike.group].bank
        for row, sign in strike.rows:
            drive = sign * bank.per_event_pickup_gains[row]
            mats[strike.group][strike.event] += drive
    return mats
