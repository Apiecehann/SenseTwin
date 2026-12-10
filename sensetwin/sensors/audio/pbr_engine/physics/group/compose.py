"""Compose one contact set into a namespaced assembly.

Every member keeps the elements and junctions its own scene authored; the
group puts them under the member's name, so an element reads
``object.element`` and a port reference reads ``object.element.port``. The
sustained contacts then become ``contact`` junctions between two member
ports, each linearized by the load the pre-solve found and the curvature
radius the two support ports state.

A contact point is placed where the ported member's face sits in the group
frame: a hold names the support at ``port_a`` and the ported body at
``port_b``, so the load acts on the body at ``port_b``. The curvature radius
is the series combination of the radii the two support ports state; a flat
port contributes no curvature, and a pair that states no radius at all is
rejected rather than given a guessed contact size.
"""
from __future__ import annotations

from typing import NamedTuple

from ..graph.contact_profile import ContactProfile
from ..graph.spec import AssemblySpec, JunctionSpec, split_port_ref
from .components import local_ref, object_of
from .model import Group, GroupObject, GroupObjectError
from .namespace import merge, namespaced
from .statics import AppliedLoad, ContactPoint


class ContactPair(NamedTuple):
    """One bindable place in the group frame, before it carries a load."""

    port_a: str
    port_b: str
    position_m: tuple[float, float, float]
    radius_m: float


def contacts(part) -> tuple[ContactPair, ...]:
    """Every sustained contact of one set, placed and sized."""
    members = {member.id: member for member in part.members}
    return tuple(_contact(members, a, b) for a, b in part.pairs)


def compose_group(group: Group) -> AssemblySpec:
    """The group's namespaced assembly, with its contacts as junctions."""
    merged = merge(
        tuple(namespaced(member.id, member.spec) for member in group.members)
    )
    return AssemblySpec(
        merged.elements,
        merged.junctions + _contact_junctions(group.contacts),
        contact_ports=merged.contact_ports,
        support_ports=merged.support_ports,
        name=merged.name,
    )


def boundary_load(member: GroupObject, load) -> AppliedLoad:
    """A declared force, at its port's place in the group frame."""
    port = _any_port(member, load.port)
    return AppliedLoad(tuple(load.force_n), _placed(member, port))


def contact_radius(face_a, face_b) -> float:
    """The pair curvature radius, from the radii two faces state."""
    inverse = _curvature(face_a) + _curvature(face_b)
    if inverse <= 0.0:
        raise GroupObjectError(
            "A contact needs a curvature radius on one of its ports"
        )
    return 1.0 / inverse


def _contact(members, port_a: str, port_b: str) -> ContactPair:
    member_a = _member(members, port_a)
    member_b = _member(members, port_b)
    face_a = _support_port(member_a, port_a)
    face_b = _support_port(member_b, port_b)
    return ContactPair(
        port_a, port_b, _placed(member_b, face_b),
        contact_radius(face_a, face_b),
    )


def _member(members, ref: str) -> GroupObject:
    member = members.get(object_of(ref))
    if member is None:
        raise GroupObjectError(f"Unknown group member in {ref!r}")
    return member


def _support_port(member: GroupObject, ref: str):
    if local_ref(ref) not in member.spec.support_ports:
        raise GroupObjectError(
            f"{ref!r} is not a support port of member {member.id!r}"
        )
    port = _port(member, ref)
    if port.kind not in {"point", "area", "ring", "line"}:
        raise GroupObjectError(f"Support port {ref!r} cannot be bound")
    return port


def _any_port(member: GroupObject, ref: str):
    if object_of(ref) != member.id:
        raise GroupObjectError(
            f"Boundary load port {ref!r} belongs to another member"
        )
    return _port(member, ref)


def _port(member: GroupObject, ref: str):
    element_id, port_id = split_port_ref(local_ref(ref))
    element = _element(member, element_id)
    port = next((item for item in element.ports if item.id == port_id), None)
    if port is None:
        raise GroupObjectError(f"Unknown port {ref!r}")
    return port


def _element(member: GroupObject, element_id: str):
    element = next(
        (item for item in member.spec.elements if item.id == element_id), None
    )
    if element is None:
        raise GroupObjectError(f"Unknown element {element_id!r}")
    return element


def _placed(member: GroupObject, port):
    return tuple(member.pose.apply(port.position))


def _curvature(port) -> float:
    return 0.0 if port.radius_m is None else 1.0 / float(port.radius_m)


def _contact_junctions(entries) -> tuple[JunctionSpec, ...]:
    return tuple(
        JunctionSpec(
            f"contact{index}", "contact", (entry.port_a, entry.port_b),
            contact_profile=ContactProfile(entry.load_n, entry.radius_m),
        )
        for index, entry in enumerate(entries)
    )
