"""Structural validation for an assembly spec.

Kept apart from the data classes so the schema file stays a readable
vocabulary and the validation file can be read as one checklist. One
element's own rules live in ``validate_element``; this module checks the
spec around them.
"""
from __future__ import annotations

from .spec import AssemblySpec, AssemblySpecError, port_index
from .validate_element import validate_element
from .validate_frame_line import validate_frame_line_sets
from .validate_junctions import validate_junction
from .validate_support import validate_support_ports


def _unique_ids(items, label: str) -> None:
    identifiers = [item.id for item in items]
    if len(set(identifiers)) != len(identifiers):
        raise AssemblySpecError(f"{label} ids must be unique")


def _contact_refs(spec: AssemblySpec, refs: dict[str, str]) -> None:
    _unique_contact_refs(spec)
    for ref in spec.contact_ports:
        if ref not in refs:
            raise AssemblySpecError(f"Unknown contact port {ref!r}")


def _unique_contact_refs(spec: AssemblySpec) -> None:
    if len(set(spec.contact_ports)) != len(spec.contact_ports):
        raise AssemblySpecError("Contact port references must be unique")


def _validate_elements(spec: AssemblySpec) -> None:
    for element in spec.elements:
        validate_element(element)


def _validate_junctions(spec: AssemblySpec, refs: dict[str, str]) -> None:
    for junction in spec.junctions:
        validate_junction(junction, refs)


def validate_spec(spec: AssemblySpec) -> None:
    """Validate every element, junction and contact port in the spec."""
    if not spec.elements:
        raise AssemblySpecError("An assembly needs at least one element")
    _unique_ids(spec.elements, "Element")
    _validate_elements(spec)
    refs = port_index(spec)
    _unique_ids(spec.junctions, "Junction")
    _validate_junctions(spec, refs)
    _contact_refs(spec, refs)
    validate_support_ports(spec, refs)
    validate_frame_line_sets(spec, refs)
