"""Structural validation for an assembly spec.

Kept apart from the data classes so the schema file stays a readable
vocabulary and the validation file can be read as one checklist. One
element's own rules live in ``validate_element``; this module checks the
spec around them.
"""
from __future__ import annotations

from .spec import AssemblySpec, AssemblySpecError, port_index
from .validate_element import validate_element
from .validate_junctions import validate_junction
from .validate_support import validate_support_ports


def validate_spec(spec: AssemblySpec) -> None:
    """Validate every element, junction and contact port in the spec."""
    if not spec.elements:
        raise AssemblySpecError("An assembly needs at least one element")
    element_ids = [element.id for element in spec.elements]
    if len(set(element_ids)) != len(element_ids):
        raise AssemblySpecError("Element ids must be unique")
    for element in spec.elements:
        validate_element(element)
    refs = port_index(spec)
    junction_ids = [junction.id for junction in spec.junctions]
    if len(set(junction_ids)) != len(junction_ids):
        raise AssemblySpecError("Junction ids must be unique")
    for junction in spec.junctions:
        validate_junction(junction, refs)
    for ref in spec.contact_ports:
        if ref not in refs:
            raise AssemblySpecError(f"Unknown contact port {ref!r}")
    validate_support_ports(spec, refs)
