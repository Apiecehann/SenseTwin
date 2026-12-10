"""One group's namespace: every member's ids carry the member's name.

A scene is authored for one object, so its element, port and junction ids are
local. A group solves several objects in one assembly, so those ids have to be
unique without renaming the physics: the member's name becomes the outer level
and a port reference grows one level, ``object.element.port``. The split of a
reference is therefore at its last separator, which is the port's own.
"""
from __future__ import annotations

from dataclasses import replace

from ..graph.spec import AssemblySpec, AssemblySpecError


def namespaced(object_id: str, spec: AssemblySpec) -> AssemblySpec:
    """One object's spec with every id and reference placed under its name."""
    _check_object_id(object_id)
    _check_port_ids(spec)
    return AssemblySpec(
        tuple(_element(object_id, element) for element in spec.elements),
        tuple(_junction(object_id, item) for item in spec.junctions),
        contact_ports=_refs(object_id, spec.contact_ports),
        support_ports=_refs(object_id, spec.support_ports),
        name=object_id,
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
            if "." in port.id:
                raise AssemblySpecError(
                    f"element {element.id!r}: port id {port.id!r} cannot "
                    "contain a dot"
                )


def _check_unique(parts) -> None:
    names = [part.name for part in parts]
    if len(set(names)) != len(names):
        raise AssemblySpecError("Group members need unique ids")


def _element(object_id: str, element):
    return replace(element, id=f"{object_id}.{element.id}")


def _junction(object_id: str, item):
    return replace(
        item,
        id=f"{object_id}.{item.id}",
        ports=tuple(f"{object_id}.{ref}" for ref in item.ports),
    )


def _refs(object_id: str, refs) -> tuple[str, ...]:
    return tuple(f"{object_id}.{ref}" for ref in refs)
