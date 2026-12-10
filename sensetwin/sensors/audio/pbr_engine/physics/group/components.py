"""Contact sets: the members one interval's sustained contacts bind together.

A group is the contact set one render listens to. The sustained records of
one interval form an undirected graph on the objects they name, and each
connected component is one group: its members, the contacts between them
and the boundary loads acting on them. A chain is one group, and two
blocks resting on one table are one group too — the table is a single
member of it, so its surface exists once and needs no numeric fold.

A contact record's direction decides which face the event drives, which
the routing reads; it does not decide which group a member joins. A
member that moves between contact sets over time is the group switch, not
a shared member: two intervals compile two groups and no state crosses.

The module also rejects the identities a group cannot resolve: a duplicate
member id, a record that is not a hold, a contact with one port or one
member, a repeated pair, and a reference to an object or a port the scene
never opened.
"""
from __future__ import annotations

from dataclasses import dataclass

from ...core.contact_record import ContactRecord
from .model import GroupObject, GroupObjectError
from .namespace import display_name


@dataclass(frozen=True)
class ContactComponent:
    """One contact set before its pre-solve: members and bound pairs."""

    id: str
    members: tuple[GroupObject, ...]
    pairs: tuple[tuple[str, str], ...]
    normals: tuple[tuple[float, float, float] | None, ...] = ()
    """Optional contact normals, in the same order as ``pairs``."""


def object_of(ref: str) -> str:
    """The member a namespaced ``object.element.port`` reference names.

    An object id cannot contain a separator, so the first segment is the
    member and the rest is its own element and port.
    """
    head, separator, rest = ref.partition(".")
    if not separator or not head or "." not in rest:
        raise GroupObjectError(
            f"Port reference {ref!r} must read object.element.port"
        )
    return head


def local_ref(ref: str) -> str:
    """The member's own ``element.port`` with the group prefix removed."""
    _, separator, rest = ref.partition(".")
    if not separator or "." not in rest:
        raise GroupObjectError(
            f"Port reference {ref!r} must read object.element.port"
        )
    return rest


def components(objects, holds=()) -> tuple[ContactComponent, ...]:
    """The contact sets one interval's sustained records form."""
    members = _members(objects)
    bindings = _pairs(members, holds)
    sets = _sets(members, _adjacency(bindings))
    parts = tuple(_component(members, ids, bindings) for ids in sets)
    _check_bound_ports(parts)
    return tuple(sorted(parts, key=lambda part: part.id))


def shared_members(parts) -> tuple[str, ...]:
    """The member ids that more than one contact set contains.

    A group is a connected component, so one interval never returns one and
    the empty tuple is the invariant a caller can assert: a non-empty answer
    means the caller combined several intervals' groups.
    """
    counts: dict[str, int] = {}
    for part in parts:
        for member in part.members:
            counts[member.id] = counts.get(member.id, 0) + 1
    return tuple(sorted(name for name, count in counts.items() if count > 1))


def _members(objects) -> dict[str, GroupObject]:
    table: dict[str, GroupObject] = {}
    for member in objects:
        if member.id in table:
            raise GroupObjectError(
                f"Group member id {member.id!r} is used twice"
            )
        table[member.id] = member
    if not table:
        raise GroupObjectError("A group needs at least one member")
    return table


def _pairs(members, holds):
    pairs = []
    seen: set[tuple[str, str]] = set()
    for hold in holds:
        pair = _pair_of(members, hold)
        key = pair[:2]
        if key in seen:
            raise GroupObjectError(
                f"Contact {key[0]!r} -> {key[1]!r} is stated twice"
            )
        seen.add(key)
        pairs.append(pair)
    return tuple(pairs)


def _pair_of(members, hold):
    _check_record(hold)
    _check_bound_port(members, hold.port_a)
    _check_bound_port(members, hold.port_b)
    if hold.port_a == hold.port_b:
        raise GroupObjectError("A contact needs two different ports")
    if object_of(hold.port_a) == object_of(hold.port_b):
        raise GroupObjectError("A contact needs two different members")
    return hold.port_a, hold.port_b, hold.normal


def _check_record(hold) -> None:
    if not isinstance(hold, ContactRecord):
        raise GroupObjectError("A group reads contact records")
    if hold.kind != "hold":
        raise GroupObjectError(
            f"A {hold.kind} record is not a sustained contact"
        )


def _check_bound_port(members, ref: str) -> None:
    member = _member(members, ref)
    if local_ref(ref) not in member.spec.support_ports:
        raise GroupObjectError(
            f"{ref!r} is not a support port of member {member.id!r}"
        )


def _member(members, ref: str) -> GroupObject:
    member = members.get(object_of(ref))
    if member is None:
        raise GroupObjectError(
            f"Unknown group member in port reference {ref!r}"
        )
    return member


def _adjacency(pairs):
    """The undirected contact neighbours of every object, in order."""
    table: dict[str, list[str]] = {}
    for support, ported, _ in pairs:
        _append(table, object_of(support), object_of(ported))
        _append(table, object_of(ported), object_of(support))
    return table


def _append(table, key: str, value: str) -> None:
    values = table.setdefault(key, [])
    if value not in values:
        values.append(value)


def _sets(members, adjacency) -> tuple[frozenset[str], ...]:
    found: list[frozenset[str]] = []
    seen: set[str] = set()
    for object_id in sorted(members):
        if object_id in seen:
            continue
        part = _reach(object_id, adjacency)
        seen.update(part)
        found.append(part)
    return tuple(found)


def _reach(start: str, adjacency) -> frozenset[str]:
    """One member and every member its contacts reach, transitively."""
    seen: set[str] = set()
    pending = [start]
    while pending:
        object_id = pending.pop()
        if object_id in seen:
            continue
        seen.add(object_id)
        pending.extend(adjacency.get(object_id, ()))
    return frozenset(seen)


def _component(members, ids, bindings) -> ContactComponent:
    chosen = tuple(members[name] for name in sorted(ids))
    within = _bindings_within(ids, bindings)
    return ContactComponent(
        display_name(member.id for member in chosen),
        chosen,
        tuple(pair[:2] for pair in within),
        tuple(pair[2] for pair in within),
    )


def _bindings_within(ids, bindings):
    return tuple(
        binding for binding in bindings
        if object_of(binding[0]) in ids and object_of(binding[1]) in ids
    )


def _check_bound_ports(parts) -> None:
    """A contact set binds one place once."""
    for part in parts:
        bound = [ref for pair in part.pairs for ref in pair]
        if len(set(bound)) != len(bound):
            raise GroupObjectError(
                f"Group {part.id!r} binds one port more than once"
            )
