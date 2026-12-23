"""One group's namespace: every member's ids carry the member's name.

A scene is authored for one object, so its element, port and junction ids are
local. A group solves several objects in one assembly, so those ids have to be
unique without renaming the physics: the member's name becomes the outer level
and a port reference grows one level, ``object.element.port``. The split of a
reference is therefore at its last separator, which is the port's own.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

from ..graph.spec import AssemblySpec, AssemblySpecError

if TYPE_CHECKING:
    from .model import ObjectPose


def display_id(object_id: str) -> str:
    """Escape one object id so a display name has one reversible spelling."""
    return object_id.replace("\\", "\\\\").replace("+", "\\+")


def display_name(object_ids) -> str:
    """The joined display id of one group, with ordinary ``A+B`` unchanged."""
    return "+".join(display_id(object_id) for object_id in object_ids)


def decode_display_name(value: str) -> tuple[str, ...]:
    """Recover the member ids from a display name produced by this module."""
    _check_display_name(value)
    parts = [""]
    for token in re.findall(r"\\.|[^\\]+", value):
        _decode_token(parts, token)
    if not all(parts):
        raise AssemblySpecError("A group display name has an empty member id")
    return tuple(parts)


def _check_display_name(value: str) -> None:
    if not isinstance(value, str):
        raise AssemblySpecError("A group display name must be a string")
    if "\\" in re.sub(r"\\.", "", value):
        raise AssemblySpecError("A group display name has a dangling escape")


def _decode_token(parts: list[str], token: str) -> None:
    if len(token) == 2 and token[0] == "\\":
        if token[1] not in {"\\", "+"}:
            raise AssemblySpecError(
                "A group display name has an invalid escape"
            )
        parts[-1] += token[1]
        return
    chunks = token.split("+")
    parts[-1] += chunks[0]
    parts.extend(chunks[1:])


def namespaced(object_id: str, spec: AssemblySpec,
               pose: ObjectPose | None = None) -> AssemblySpec:
    """Place one object's spec under its id, optionally transforming its ports.

    With no pose the original records are retained bit for bit. A stated pose
    fills derived group-frame coordinates while local modal geometry stays
    unchanged; the receiver remains fixed in the group frame.
    """
    _check_object_id(object_id)
    _check_port_ids(spec)
    return AssemblySpec(
        tuple(_element(object_id, element, pose) for element in spec.elements),
        tuple(_junction(object_id, item) for item in spec.junctions),
        contact_ports=_refs(object_id, spec.contact_ports),
        support_ports=_refs(object_id, spec.support_ports),
        name=display_id(object_id),
    )


def merge(specs) -> AssemblySpec:
    """Namespaced member specs as one assembly with no binding between them."""
    parts = tuple(specs)
    if not parts:
        raise AssemblySpecError("A group needs at least one member")
    _check_unique(parts)
    return AssemblySpec(
        tuple(item for part in parts for item in part.elements),
        tuple(item for part in parts for item in part.junctions),
        contact_ports=tuple(
            ref for part in parts for ref in part.contact_ports),
        support_ports=tuple(
            ref for part in parts for ref in part.support_ports),
        name="+".join(part.name for part in parts),
    )


def _check_object_id(object_id: str) -> None:
    if not isinstance(object_id, str) or not object_id:
        raise AssemblySpecError("A group member needs a non-empty id")
    if "." in object_id:
        raise AssemblySpecError(
            f"Group member id {object_id!r} cannot contain a dot"
        )


def _check_port_ids(spec: AssemblySpec) -> None:
    for element in spec.elements:
        for port in element.ports:
            _check_port_id(element, port)


def _check_port_id(element, port) -> None:
    if "." in port.id:
        raise AssemblySpecError(
            f"element {element.id!r}: port id {port.id!r} cannot "
            "contain a dot"
        )


def _check_unique(parts) -> None:
    names = [part.name for part in parts]
    if len(set(names)) != len(names):
        raise AssemblySpecError("Group members need unique ids")


def _element(object_id: str, element, pose: ObjectPose | None):
    if pose is None:
        return replace(element, id=f"{object_id}.{element.id}")
    return replace(
        element,
        id=f"{object_id}.{element.id}",
        ports=_group_ports(element, pose),
        group_face_position=pose.apply(element.face_position),
        group_face_normal=pose.apply_normal(element.face_normal),
        group_face_rotation=pose.rotation or (
            (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        group_face_receiver=element.face_receiver,
    )


def _group_ports(element, pose: ObjectPose):
    return tuple(
        replace(
            port,
            group_position=pose.apply(port.position),
            group_normal=pose.apply_normal(port.normal),
            group_direction=pose.apply_normal(port.direction),
        )
        for port in element.ports
    )


def _junction(object_id: str, item):
    ports = _refs(object_id, item.ports)
    if item.fixed_endpoint:
        anchor = item.ports[1].removeprefix("Fixed.")
        ports = (ports[0], f"Fixed.{object_id}.{anchor}")
    return replace(item, id=f"{object_id}.{item.id}", ports=ports)


def _refs(object_id: str, refs) -> tuple[str, ...]:
    return tuple(f"{object_id}.{ref}" for ref in refs)
