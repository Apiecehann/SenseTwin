"""Validation for the opt-in physical vector-traction contract."""
from __future__ import annotations

import math

from ..modal.free_disk import valid_budget
from ..modal.supported_disk import BOUNDARIES
from .spec import AssemblySpecError, ElementSpec


def _require(condition: bool, element: ElementSpec, message: str) -> None:
    if not condition:
        raise AssemblySpecError(f"element {element.id!r}: {message}")


def validate_vector_traction(element: ElementSpec) -> None:
    """Dispatch physical traction by element geometry."""
    _require(isinstance(element.vector_traction, bool),
             element, "vector_traction must be boolean")
    if not element.vector_traction:
        _require((element.planform, element.boundary) != ("circular", "free"),
                 element, "free disk requires vector traction")
        _require(not (element.kind == "rod" and element.rigid_body),
                 element, "rigid rod requires vector traction")
        return
    _geometry(element)


def _geometry(element):
    if element.kind == "rod":
        from .validate_rod import validate_rod
        return validate_rod(element)
    if element.solid_basis == "sphere":
        from .sphere_vector import validate_sphere
        return validate_sphere(element)
    _flat(element)


def _flat(element):
    rigid = element.kind in {"plate", "solid"} and element.rigid_body
    _require(rigid, element, "vector traction needs a rigid plate or block")
    block = element.kind != "solid" or element.solid_basis == "block"
    _require(block, element, "vector traction needs a plate or block")
    ports = all(port.kind in {"point", "area"} for port in element.ports)
    _require(ports, element, "vector traction ports must be point or area")
    if element.planform == "circular":
        _disk(element)


def _disk(element):
    radius, second, thickness = element.dims_m
    _require(second == radius and thickness == element.thickness_m,
             element, "disk needs equal radii and matching thickness")
    _disk_boundary(element)
    overrides = (element.profile, element.rigid_mass_kg)
    if element.boundary != "free":
        overrides += (element.modal_mass_kg,)
    _require(all(item is None for item in overrides), element,
             "disk inertia requires homogeneous material and dimensions")
    _disk_frame(element)
    for port in element.ports:
        _disk_port(element, port, radius, thickness)


def _disk_boundary(element):
    if element.boundary == "free":
        if element.max_modes is not None:
            _require(valid_budget(element.max_modes), element,
                     "free disk requires complete angular families")
        return
    _require(element.boundary in BOUNDARIES, element,
             "disk needs free, clamped or simply supported bending")


def _disk_frame(element):
    _require(not element.rim_orders and not element.frame_boundary,
             element, "vector disk does not carry boundary lifts")
    _require(tuple(element.face_position) == (0, 0, 0), element,
             "disk requires a centred local face")
    _require(tuple(element.face_normal) == (0, 0, 1), element,
             "disk requires a local +z face")


def _disk_port(element, port, radius, thickness):
    x, y, z = port.position
    _require(tuple(port.normal) in ((0, 0, 1), (0, 0, -1)), element,
             "disk traction requires a planar face normal")
    _require(math.isclose(z, port.normal[2] * thickness / 2), element,
             "disk port must lie on the stated face")
    _require(math.hypot(x, y) <= radius * (1 + 1e-12), element,
             "disk port outside radius")
    _require(not port.footing, element, "disk ports include bending")
    if port.kind == "area":
        area = math.pi * radius ** 2
        _require(x == y == 0, element, "disk area port must be centred")
        _require(port.area_m2 is None or math.isclose(port.area_m2, area),
                 element, "disk area port must span the whole face")
