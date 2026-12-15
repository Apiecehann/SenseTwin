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

import math
from typing import NamedTuple

from ..graph.contact_profile import ContactProfile
from ..graph.spec import AssemblySpec, JunctionSpec, split_port_ref
from .components import local_ref, object_of
from .external import support_junctions
from .model import (
    ContactGeometryError, Group, GroupObject, GroupObjectError,
)
from .namespace import merge, namespaced
from .statics import AppliedLoad, ContactPoint

# Point/area coincidence and normal collinearity share the engine's existing
# 1e-9 geometric tolerance; positions are metres in the group frame.
_CONTACT_TOLERANCE = 1.0e-9
_POINT_FACE_KINDS = frozenset({"point", "area"})


class ContactPair(NamedTuple):
    """One bindable place in the group frame, before it carries a load.

    ``line_stiffness_n_m2`` is set when both faces are lines: the pair is then
    a distributed spring whose stiffness per unit length is the series of the
    two faces' own line stiffnesses, not a point Hertz contact.
    """

    port_a: str
    port_b: str
    position_m: tuple[float, float, float]
    radius_m: float | None
    line_stiffness_n_m2: float | None = None
    kind: str = "contact"


def contacts(part, validate_geometry: bool = True) -> tuple[ContactPair, ...]:
    """Every sustained contact of one set, placed, checked and sized.

    Point and area faces must meet within 1e-9 m. When the source record
    states a normal, it must be collinear with both rotated face normals.
    Line and ring contacts keep their own specialized rules. Telemetry's
    abstract bindings opt out when their support ports are not coincident.
    """
    members = {member.id: member for member in part.members}
    normals = _contact_normals(part)
    return tuple(
        _contact(members, a, b, normal, validate_geometry)
        for (a, b), normal in zip(part.pairs, normals)
    )


def _contact_normals(part):
    if not part.normals:
        return (None,) * len(part.pairs)
    if len(part.normals) != len(part.pairs):
        raise GroupObjectError("Contact normals must match the contact pairs")
    return part.normals


def compose_group(group: Group) -> AssemblySpec:
    """The group's namespaced assembly, with its contacts as junctions."""
    merged = merge(
        tuple(namespaced(member.id, member.spec, member.pose)
              for member in group.members)
    )
    return AssemblySpec(
        merged.elements,
        merged.junctions + _contact_junctions(group.contacts)
        + support_junctions(
            group.supports, group.members,
            tuple(ref for contact in group.contacts
                  for ref in (contact.port_a, contact.port_b))),
        contact_ports=merged.contact_ports,
        support_ports=merged.support_ports,
        name=merged.name,
    )


def boundary_load(member: GroupObject, load) -> AppliedLoad:
    """A declared force, at its port's place in the group frame."""
    from ..graph.pose import port_group_position

    port = _any_port(member, load.port)
    return AppliedLoad(tuple(load.force_n), port_group_position(port))


def support_position(member: GroupObject, ref: str):
    """One support port's placed position, without binding another face."""
    return _placed(member, _support_port(member, ref))


def contact_radius(face_a, face_b) -> float:
    """The pair curvature radius, from the radii two faces state."""
    inverse = _curvature(face_a) + _curvature(face_b)
    if inverse <= 0.0:
        raise GroupObjectError(
            "A contact needs a curvature radius on one of its ports"
        )
    return 1.0 / inverse


def _contact(members, port_a: str, port_b: str, normal,
             validate_geometry: bool) -> ContactPair:
    member_a = _member(members, port_a)
    member_b = _member(members, port_b)
    face_a = _support_port(member_a, port_a)
    face_b = _support_port(member_b, port_b)
    position_b = _placed(member_b, face_b)
    if validate_geometry:
        _check_contact_geometry(member_a, face_a, member_b, face_b,
                                position_b, normal)
    line_stiffness = _line_series(face_a, face_b)
    radius = None if line_stiffness is not None else contact_radius(
        face_a, face_b)
    return ContactPair(
        port_a, port_b, position_b, radius, line_stiffness,
        _contact_kind(face_a, face_b),
    )


def _check_contact_geometry(member_a, face_a, member_b, face_b,
                            position_b, normal) -> None:
    if not _point_pair(face_a, face_b):
        return
    _check_positions(member_a, face_a, position_b)
    if normal is not None:
        _check_contact_normal(member_a, face_a, member_b, face_b, normal)


def _check_positions(member_a, face_a, position_b) -> None:
    position_a = _placed(member_a, face_a)
    if any(abs(a - b) > _CONTACT_TOLERANCE
           for a, b in zip(position_a, position_b)):
        raise ContactGeometryError(
            "Point or area contact faces must coincide")


def _point_pair(face_a, face_b) -> bool:
    return (face_a.kind in _POINT_FACE_KINDS
            and face_b.kind in _POINT_FACE_KINDS)


def _check_contact_normal(member_a, face_a, member_b, face_b, normal) -> None:
    faces = (
        (member_a, face_a.normal),
        (member_b, face_b.normal),
    )
    if not all(_collinear(normal, member.pose.apply_normal(face))
               for member, face in faces):
        raise ContactGeometryError(
            "A contact normal must be collinear with both face normals"
        )


def _collinear(first, second) -> bool:
    cross = (first[1] * second[2] - first[2] * second[1],
             first[2] * second[0] - first[0] * second[2],
             first[0] * second[1] - first[1] * second[0])
    scale = math.hypot(*first) * math.hypot(*second)
    return math.hypot(*cross) <= _CONTACT_TOLERANCE * scale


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
    placed = namespaced(member.id, member.spec, member.pose)
    return _spec_port(placed, ref, prefix=f"{member.id}.")


def _port(member: GroupObject, ref: str):
    return _spec_port(member.spec, ref)


def _spec_port(spec: AssemblySpec, ref: str, prefix: str = ""):
    element_id, port_id = split_port_ref(local_ref(ref))
    element = _spec_element(spec, f"{prefix}{element_id}")
    port = next((item for item in element.ports if item.id == port_id), None)
    if port is None:
        raise GroupObjectError(f"Unknown port {ref!r}")
    return port


def _element(member: GroupObject, element_id: str):
    return _spec_element(member.spec, element_id)


def _spec_element(spec: AssemblySpec, element_id: str):
    element = next(
        (item for item in spec.elements if item.id == element_id), None
    )
    if element is None:
        raise GroupObjectError(f"Unknown element {element_id!r}")
    return element


def _placed(member: GroupObject, port):
    return tuple(member.pose.apply(port.position))


def _curvature(port) -> float:
    if port.kind == "ring":
        return 0.0
    return 0.0 if port.radius_m is None else 1.0 / float(port.radius_m)


def _contact_kind(face_a, face_b) -> str:
    other = _ring_other(face_a, face_b)
    if other is None:
        return "contact"
    if other.kind not in {"point", "area"}:
        raise GroupObjectError("A ring needs one point or area face")
    return "ring_contact"


def _ring_other(face_a, face_b):
    if face_a.kind == "ring":
        return face_b
    if face_b.kind == "ring":
        return face_a
    return None


def _line_series(face_a, face_b) -> float | None:
    """The series line stiffness of a line pair, or None for any other pair.

    A face that states no line stiffness is rigid on that side, so it adds no
    compliance. A pair that states none at all is rejected by the junction
    validator instead of being given a guessed line stiffness.
    """
    if face_a.kind != "line" or face_b.kind != "line":
        return None
    inverse = _line_compliance(face_a) + _line_compliance(face_b)
    if inverse <= 0.0:
        raise GroupObjectError(
            "A line contact needs a line stiffness on one of its ports"
        )
    return 1.0 / inverse


def _line_compliance(port) -> float:
    stiffness = port.line_stiffness_n_m2
    return 0.0 if stiffness is None else 1.0 / float(stiffness)


def _contact_junctions(entries) -> tuple[JunctionSpec, ...]:
    return tuple(_junction(index, entry)
                 for index, entry in enumerate(entries))


def _junction(index: int, entry) -> JunctionSpec:
    if entry.line_stiffness_n_m2 is None:
        return JunctionSpec(
            f"contact{index}", entry.kind, (entry.port_a, entry.port_b),
            contact_profile=ContactProfile(entry.load_n, entry.radius_m),
            tangential_stiffness_n_m=entry.tangential_stiffness_n_m,
            tangential_damping_ns_m=entry.tangential_damping_ns_m,
        )
    return JunctionSpec(
        f"contact{index}", "line_contact", (entry.port_a, entry.port_b),
        line_stiffness_n_m2=entry.line_stiffness_n_m2,
    )
