"""One port's checklist: kind, position and the shape it samples.

Kept apart from the element checklist so both files stay readable.
"""
from __future__ import annotations

import math

from .spec import (
    AssemblySpecError,
    ElementSpec,
    PORT_KINDS,
    PortSpec,
)
from .validate_common import is_positive

_ELEMENT_PORT_KINDS = {
    "plate": frozenset({"point", "area", "ring", "line"}),
    "shell": frozenset({"point", "ring"}),
    "cap": frozenset({"point", "ring"}),
    "solid": frozenset({"point", "area"}),
    "rod": frozenset({"point"}),
    "beam": frozenset({"point"}),
    "thick_plate": frozenset({"point", "area"}),
    "porous": frozenset({"point", "area"}),
    "layer": frozenset({"point", "area"}),
    "wall": frozenset({"point"}),
    "air_volume": frozenset({"area", "volume"}),
    "air_column": frozenset({"area", "volume"}),
    "duct": frozenset({"area", "volume"}),
    "frame": frozenset({"line"}),
}


def _validate_port_position(port: PortSpec, where: str) -> None:
    vectors = (("position", port.position), ("normal", port.normal),
               ("direction", port.direction))
    for name, value in vectors:
        if len(value) != 3 or not all(math.isfinite(float(v)) for v in value):
            raise AssemblySpecError(
                f"{where}: {name} must be three finite numbers"
            )
    if port.radius_m is not None and not is_positive(port.radius_m):
        raise AssemblySpecError(
            f"{where}: radius_m must be positive and finite"
        )
    if port.area_m2 is not None and not is_positive(port.area_m2):
        raise AssemblySpecError(
            f"{where}: area_m2 must be positive and finite"
        )


def _validate_ring_port(port: PortSpec, where: str) -> None:
    if port.kind != "ring":
        return
    if port.radius_m is None:
        raise AssemblySpecError(f"{where}: a ring port needs radius_m")
    if port.samples < 4:
        raise AssemblySpecError(
            f"{where}: a ring port needs at least 4 samples"
        )


def _validate_line_port(element: ElementSpec, port: PortSpec,
                        where: str) -> None:
    if port.kind != "line":
        return
    if not is_positive(port.length_m):
        raise AssemblySpecError(f"{where}: a line port needs length_m")
    if port.samples < 2:
        raise AssemblySpecError(
            f"{where}: a line port needs at least 2 samples"
        )
    norm = math.hypot(*(float(v) for v in port.direction))
    if norm <= 0.0:
        raise AssemblySpecError(f"{where}: line direction must be non-zero")
    if element.kind == "plate" and abs(float(port.direction[2])) > 1.0e-12:
        raise AssemblySpecError(
            f"{where}: a plate line port must lie in its plane"
        )


def _footprint_owner(element: ElementSpec, port: PortSpec) -> bool:
    """Whether the element can interpret a point's local footprint."""
    if port.kind != "point":
        return False
    return element.kind == "plate" and element.planform == "rectangular"


def _validate_footprint_shape(element: ElementSpec, port: PortSpec,
                              where: str) -> None:
    if port.footprint_radius_m is None:
        return
    if _footprint_owner(element, port):
        return
    raise AssemblySpecError(
        f"{where}: footprint_radius_m needs a rectangular plate point"
    )


def _validate_footprint_size(port: PortSpec, where: str) -> None:
    if port.footprint_radius_m is None:
        return
    if is_positive(port.footprint_radius_m):
        return
    raise AssemblySpecError(
        f"{where}: footprint_radius_m must be positive and finite"
    )


def _validate_footing(port: PortSpec, where: str) -> None:
    if port.footing and port.kind != "point":
        raise AssemblySpecError(
            f"{where}: only a point port can be a footing"
        )


def validate_port(element: ElementSpec, port: PortSpec) -> None:
    """Run one port's checks against the element that owns it."""
    where = f"element {element.id!r} port {port.id!r}"
    if port.kind not in PORT_KINDS:
        raise AssemblySpecError(f"{where}: unknown port kind {port.kind!r}")
    if port.kind not in _ELEMENT_PORT_KINDS[element.kind]:
        raise AssemblySpecError(
            f"{where}: a {element.kind} cannot own a {port.kind} port"
        )
    _validate_port_position(port, where)
    _validate_ring_port(port, where)
    _validate_line_port(element, port, where)
    _validate_footprint_shape(element, port, where)
    _validate_footprint_size(port, where)
    _validate_footing(port, where)
