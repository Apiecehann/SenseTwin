"""Validation for the opt-in physical vector-traction contract."""
from __future__ import annotations

from .spec import AssemblySpecError, ElementSpec


def _require(condition: bool, element: ElementSpec, message: str) -> None:
    if not condition:
        raise AssemblySpecError(f"element {element.id!r}: {message}")


def validate_vector_traction(element: ElementSpec) -> None:
    """Keep vector channels inside the rigid plate/block reduced model."""
    _require(isinstance(element.vector_traction, bool),
             element, "vector_traction must be boolean")
    if not element.vector_traction:
        return
    rigid = element.kind in {"plate", "solid"} and element.rigid_body
    _require(rigid, element, "vector traction needs a rigid plate or block")
    rectangular = element.planform == "rectangular"
    block = element.kind != "solid" or element.solid_basis == "block"
    _require(rectangular and block,
             element, "vector traction needs a rectangular plate or block")
    ports = all(port.kind in {"point", "area"} for port in element.ports)
    _require(ports, element, "vector traction ports must be point or area")
