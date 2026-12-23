"""One port's checklist: kind, vectors and the shape it samples."""
from __future__ import annotations

import math

from .spec import (
    AssemblySpecError,
    ElementSpec,
    PORT_KINDS,
    PortSpec,
)
from .validate_common import is_positive, is_unit_vector, is_vector

_ELEMENT_PORT_KINDS = {
    "plate": frozenset({"point", "area", "ring", "line", "frame_line"}),
    "frame3d": frozenset({"point", "area", "line", "frame_line"}),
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
_LINE_KINDS = frozenset({"line", "frame_line"})
_MIN_SAMPLES = {"ring": 4, "line": 2, "frame_line": 4}


def _validate_vector(value, name: str, where: str) -> None:
    if not is_vector(value):
        detail = f"{where}: {name} must be three finite numbers"
        raise AssemblySpecError(detail)


def _validate_optional_positive(port: PortSpec, name: str, where: str) -> None:
    value = getattr(port, name)
    if value is not None and not is_positive(value):
        raise AssemblySpecError(f"{where}: {name} must be positive and finite")


def _validate_unit_vector(value, name: str, where: str) -> None:
    if not is_unit_vector(value):
        raise AssemblySpecError(
            f"{where}: {name} must be a non-zero unit vector"
        )


def _validate_nonzero_vector(value, name: str, where: str) -> None:
    if math.hypot(*(float(component) for component in value)) <= 0.0:
        raise AssemblySpecError(f"{where}: {name} must be non-zero")


def _validate_optional_group_vector(port: PortSpec, name: str,
                                    where: str) -> None:
    value = getattr(port, name)
    if value is not None:
        _validate_vector(value, name, where)


def _validate_group_port(port: PortSpec, where: str) -> None:
    for name in ("group_position", "group_normal", "group_direction"):
        _validate_optional_group_vector(port, name, where)
    _validate_optional_group_normal(port, where)
    _validate_optional_group_direction(port, where)


def _validate_optional_group_normal(port: PortSpec, where: str) -> None:
    if port.group_normal is not None:
        _validate_unit_vector(port.group_normal, "group_normal", where)


def _validate_optional_group_direction(port: PortSpec, where: str) -> None:
    if port.group_direction is not None:
        _validate_nonzero_vector(port.group_direction, "group_direction",
                                 where)


def _validate_port_position(port: PortSpec, where: str) -> None:
    for name in ("position", "normal", "direction"):
        _validate_vector(getattr(port, name), name, where)
    _validate_unit_vector(port.normal, "normal", where)
    for name in ("radius_m", "area_m2"):
        _validate_optional_positive(port, name, where)


def _validate_sampled_port(port: PortSpec, where: str) -> None:
    if port.kind not in _MIN_SAMPLES:
        return
    minimum = _MIN_SAMPLES[port.kind]
    if port.samples < minimum:
        raise AssemblySpecError(
            f"{where}: a {port.kind} port needs at least {minimum} samples"
        )


def _validate_ring_port(port: PortSpec, where: str) -> None:
    if port.kind != "ring":
        return
    if port.radius_m is None:
        raise AssemblySpecError(f"{where}: a ring port needs radius_m")


def _validate_direction(port: PortSpec, where: str) -> None:
    _validate_nonzero_vector(port.direction, "line direction", where)


def _validate_plate_line_direction(element: ElementSpec, port: PortSpec,
                                   where: str) -> None:
    if element.kind != "plate":
        return
    if abs(float(port.direction[2])) > 1.0e-12:
        raise AssemblySpecError(
            f"{where}: a plate line port must lie in its plane"
        )


def _validate_line_port(element: ElementSpec, port: PortSpec,
                        where: str) -> None:
    if port.kind not in _LINE_KINDS:
        return
    if not is_positive(port.length_m):
        raise AssemblySpecError(f"{where}: a line port needs length_m")
    _validate_direction(port, where)
    _validate_plate_line_direction(element, port, where)


def _validate_line_stiffness_owner(port: PortSpec, where: str) -> None:
    if port.line_stiffness_n_m2 is None:
        return
    if port.kind not in _LINE_KINDS:
        raise AssemblySpecError(
            f"{where}: line_stiffness_n_m2 needs a line port"
        )


def _validate_line_stiffness(port: PortSpec, where: str) -> None:
    _validate_line_stiffness_owner(port, where)
    value = port.line_stiffness_n_m2
    if value is not None and not is_positive(value):
        raise AssemblySpecError(
            f"{where}: line_stiffness_n_m2 must be positive and finite"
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


def _validate_footing(port: PortSpec, where: str) -> None:
    if port.footing and port.kind != "point":
        raise AssemblySpecError(
            f"{where}: only a point port can be a footing"
        )


def _validate_cell(element, port, where):
    if port.cell_m is None:
        return
    allowed = (("plate", "point"), ("plate", "line"))
    if (element.kind, port.kind) not in allowed:
        raise AssemblySpecError(f"{where}: cell needs a plate point or line")
    _check_widths(port, where)


def _check_widths(port, where):
    if len(port.cell_m) != 2 or not all(map(is_positive, port.cell_m)):
        raise AssemblySpecError(f"{where}: invalid face cell")


def validate_port(element: ElementSpec, port: PortSpec) -> None:
    """Run one port's checks against the element that owns it."""
    where = f"element {element.id!r} port {port.id!r}"
    if port.kind not in PORT_KINDS:
        raise AssemblySpecError(f"{where}: unknown port kind {port.kind!r}")
    if port.kind not in _ELEMENT_PORT_KINDS[element.kind]:
        raise AssemblySpecError(
            f"{where}: a {element.kind} cannot own a {port.kind} port"
        )
    _validate_cell(element, port, where)
    _validate_port_position(port, where)
    _validate_group_port(port, where)
    _validate_sampled_port(port, where)
    _validate_ring_port(port, where)
    _validate_line_port(element, port, where)
    _validate_line_stiffness(port, where)
    _validate_footprint_shape(element, port, where)
    _validate_optional_positive(port, "footprint_radius_m", where)
    _validate_footing(port, where)
