"""Structural validation for an assembly spec.

Kept apart from the data classes so the schema file stays a readable
vocabulary and the validation file can be read as one checklist.
"""
from __future__ import annotations

import math

from .spec import (
    AssemblySpec,
    AssemblySpecError,
    BOUNDARIES,
    ELEMENT_KINDS,
    ElementSpec,
    JUNCTION_KINDS,
    JunctionSpec,
    PORT_KINDS,
    PortSpec,
    port_index,
)

_ELEMENT_PORT_KINDS = {
    "plate": frozenset({"point", "area", "ring"}),
    "shell": frozenset({"point", "ring"}),
    "air_volume": frozenset({"area", "volume"}),
    "duct": frozenset({"area", "volume"}),
}
_ELEMENT_PORT_MIN = {
    "glue": 2, "ground": 1, "spring": 2, "fluid": 2,
    "support": 1, "contact": 2,
}


def _is_positive(value: float) -> bool:
    return (
        isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0.0
    )


def _validate_port_position(port: PortSpec, where: str) -> None:
    for name, value in (("position", port.position), ("normal", port.normal)):
        if len(value) != 3 or not all(math.isfinite(float(v)) for v in value):
            raise AssemblySpecError(
                f"{where}: {name} must be three finite numbers"
            )
    if port.radius_m is not None and not _is_positive(port.radius_m):
        raise AssemblySpecError(
            f"{where}: radius_m must be positive and finite"
        )
    if port.area_m2 is not None and not _is_positive(port.area_m2):
        raise AssemblySpecError(f"{where}: area_m2 must be positive and finite")


def _validate_ring_port(port: PortSpec, where: str) -> None:
    if port.kind != "ring":
        return
    if port.radius_m is None:
        raise AssemblySpecError(f"{where}: a ring port needs radius_m")
    if port.samples < 4:
        raise AssemblySpecError(
            f"{where}: a ring port needs at least 4 samples"
        )


def _validate_port(element: ElementSpec, port: PortSpec) -> None:
    where = f"element {element.id!r} port {port.id!r}"
    if port.kind not in PORT_KINDS:
        raise AssemblySpecError(f"{where}: unknown port kind {port.kind!r}")
    if port.kind not in _ELEMENT_PORT_KINDS[element.kind]:
        raise AssemblySpecError(
            f"{where}: a {element.kind} cannot own a {port.kind} port"
        )
    _validate_port_position(port, where)
    _validate_ring_port(port, where)


def _validate_element_identity(element: ElementSpec) -> None:
    if not element.id or not isinstance(element.id, str):
        raise AssemblySpecError("Every element needs a non-empty string id")
    if element.kind not in ELEMENT_KINDS:
        raise AssemblySpecError(
            f"element {element.id!r}: unknown kind {element.kind!r}"
        )
    if not element.material:
        raise AssemblySpecError(f"element {element.id!r}: material is required")
    if element.max_modes < 1:
        raise AssemblySpecError(
            f"element {element.id!r}: max_modes must be >= 1"
        )


def _validate_element_geometry(element: ElementSpec) -> None:
    if len(element.dims_m) != 3 or not all(
            _is_positive(v) for v in element.dims_m):
        raise AssemblySpecError(
            f"element {element.id!r}: dims_m must be three positive "
            "finite lengths"
        )
    if element.boundary not in BOUNDARIES:
        raise AssemblySpecError(
            f"element {element.id!r}: unknown boundary {element.boundary!r}"
        )
    for name, value in (("thickness_m", element.thickness_m),
                        ("modal_mass_kg", element.modal_mass_kg)):
        if value is not None and not _is_positive(value):
            raise AssemblySpecError(
                f"element {element.id!r}: {name} must be positive and finite"
            )
    if element.kind in {"plate", "shell"} and element.thickness_m is None:
        raise AssemblySpecError(
            f"element {element.id!r}: a {element.kind} needs thickness_m"
        )


def _validate_element_ports(element: ElementSpec) -> None:
    seen: set[str] = set()
    for port in element.ports:
        if port.id in seen:
            raise AssemblySpecError(
                f"element {element.id!r}: duplicate port id {port.id!r}"
            )
        seen.add(port.id)
        _validate_port(element, port)


def _validate_element(element: ElementSpec) -> None:
    _validate_element_identity(element)
    _validate_element_geometry(element)
    _validate_element_ports(element)
    if element.profile is not None and element.kind != "plate":
        raise AssemblySpecError(
            f"element {element.id!r}: only a plate takes a plate profile"
        )


def _check_port_count(junction: JunctionSpec, count: int,
                      kind: str) -> None:
    if len(junction.ports) != count:
        raise AssemblySpecError(
            f"junction {junction.id!r}: {kind} takes exactly {count} ports"
        )


def _check_ground(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_port_count(junction, 1, "ground")


def _check_spring(junction: JunctionSpec, refs: dict[str, str]) -> None:
    stiffness = junction.stiffness_n_m or 0.0
    damping = junction.damping_ns_m or 0.0
    _check_positive_pair(junction, stiffness, damping)
    if stiffness == 0.0 and damping == 0.0:
        raise AssemblySpecError(
            f"junction {junction.id!r}: spring needs positive stiffness "
            "or damping"
        )


def _check_fluid_volume(junction: JunctionSpec) -> None:
    if not _is_positive(junction.volume_m3):
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid needs a positive volume_m3"
        )


def _check_fluid_damping(junction: JunctionSpec) -> None:
    damping = junction.damping_ns_m
    if damping is None:
        return
    value = float(damping)
    if not math.isfinite(value) or value < 0.0:
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid damping must be finite "
            "and non-negative"
        )


def _check_fluid_signs(junction: JunctionSpec) -> None:
    if junction.signs and len(junction.signs) != len(junction.ports):
        raise AssemblySpecError(
            f"junction {junction.id!r}: signs must match the port count"
        )


def _check_fluid_ports(junction: JunctionSpec, refs: dict[str, str]) -> None:
    if any(kind == "point"
           for kind in (refs[ref] for ref in junction.ports)):
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid ports must be area or volume"
        )


def _check_fluid(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_fluid_volume(junction)
    _check_fluid_damping(junction)
    _check_fluid_signs(junction)
    _check_fluid_ports(junction, refs)


def _check_positive_pair(junction: JunctionSpec, stiffness: float,
                        damping: float) -> None:
    bad = (not math.isfinite(stiffness) or not math.isfinite(damping)
           or stiffness < 0.0 or damping < 0.0)
    if bad:
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} values must be "
            "finite and non-negative"
        )


def _check_support(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_port_count(junction, 1, "support")
    stiffness = junction.stiffness_n_m or 0.0
    damping = junction.damping_ns_m or 0.0
    _check_positive_pair(junction, stiffness, damping)
    if stiffness == 0.0 and damping == 0.0:
        raise AssemblySpecError(
            f"junction {junction.id!r}: support needs positive stiffness "
            "or damping"
        )


def _check_contact_values(junction: JunctionSpec) -> tuple[float, float]:
    stiffness = junction.stiffness_n_m
    damping = junction.damping_ns_m
    if stiffness is not None or damping is not None:
        _check_positive_pair(junction, stiffness or 0.0, damping or 0.0)
    return stiffness or 0.0, damping or 0.0


def _check_contact(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_port_count(junction, 2, "contact")
    stiffness, damping = _check_contact_values(junction)
    if junction.contact_profile is None and not (stiffness or damping):
        raise AssemblySpecError(
            f"junction {junction.id!r}: contact needs a profile or "
            "explicit stiffness/damping"
        )


_JUNCTION_CHECKS = {
    "ground": _check_ground,
    "spring": _check_spring,
    "fluid": _check_fluid,
    "support": _check_support,
    "contact": _check_contact,
}


def _validate_junction(junction: JunctionSpec, refs: dict[str, str]) -> None:
    if not junction.id:
        raise AssemblySpecError("Every junction needs a non-empty string id")
    if junction.kind not in JUNCTION_KINDS:
        raise AssemblySpecError(
            f"junction {junction.id!r}: unknown kind {junction.kind!r}"
        )
    if (junction.contact_profile is not None
            and junction.kind != "contact"):
        raise AssemblySpecError(
            f"junction {junction.id!r}: only a contact takes a contact "
            "profile"
        )
    minimum = _ELEMENT_PORT_MIN[junction.kind]
    if len(junction.ports) < minimum:
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} needs at least "
            f"{minimum} ports"
        )
    for ref in junction.ports:
        if ref not in refs:
            raise AssemblySpecError(
                f"junction {junction.id!r}: unknown port reference {ref!r}"
            )
    check = _JUNCTION_CHECKS.get(junction.kind)
    if check is not None:
        check(junction, refs)


def validate_spec(spec: AssemblySpec) -> None:
    """Validate every element, junction and contact port in the spec."""
    if not spec.elements:
        raise AssemblySpecError("An assembly needs at least one element")
    element_ids = [element.id for element in spec.elements]
    if len(set(element_ids)) != len(element_ids):
        raise AssemblySpecError("Element ids must be unique")
    for element in spec.elements:
        _validate_element(element)
    refs = port_index(spec)
    junction_ids = [junction.id for junction in spec.junctions]
    if len(set(junction_ids)) != len(junction_ids):
        raise AssemblySpecError("Junction ids must be unique")
    for junction in spec.junctions:
        _validate_junction(junction, refs)
    for ref in spec.contact_ports:
        if ref not in refs:
            raise AssemblySpecError(f"Unknown contact port {ref!r}")
