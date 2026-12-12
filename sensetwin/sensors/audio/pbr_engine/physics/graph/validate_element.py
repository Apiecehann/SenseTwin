"""One element's checklist: geometry, ports, profiles and supports."""
from __future__ import annotations

import math

from ...material.si.catalog import resolve_si_material
from .drive_profile import DriveProfile
from .layer_profile import LayerProfile
from .plate_profile import PlateProfile
from .spec import (
    AssemblySpecError,
    BOUNDARIES,
    ELEMENT_KINDS,
    ElementSpec,
)
from .validate_common import is_positive
from .validate_port import validate_port
from .validate_vector import validate_vector_traction

_DRIVE_KINDS = frozenset({"solid", "shell", "cap"})
_THICKNESS_KINDS = frozenset(
    {"plate", "shell", "cap", "thick_plate", "wall"})
_RIGID_KINDS = frozenset({"plate", "solid"})
_OPTIONAL_SCALES = ("thickness_m", "modal_mass_kg", "section_area_m2")
_BASIS_RULES = {
    "solid_basis": (("block", "sphere"), frozenset({"solid"})),
    "beam_basis": (("bending", "axial"), frozenset({"beam"})),
    "layer_basis": (("shear", "compression"), frozenset({"layer"})),
}
_PROFILES = {"plate": PlateProfile, "layer": LayerProfile}


def _require(condition: bool, element: ElementSpec, message: str) -> None:
    if not condition:
        raise AssemblySpecError(f"element {element.id!r}: {message}")


def _validate_element_id(element: ElementSpec) -> None:
    if not element.id or not isinstance(element.id, str):
        raise AssemblySpecError("Every element needs a non-empty string id")


def _validate_element_properties(element: ElementSpec) -> None:
    if element.kind not in ELEMENT_KINDS:
        raise AssemblySpecError(
            f"element {element.id!r}: unknown kind {element.kind!r}"
        )
    if not element.material:
        raise AssemblySpecError(f"element {element.id!r}: material is required")
    _validate_grain_axis(element)


def _validate_grain_axis(element: ElementSpec) -> None:
    if element.grain_axis is None:
        return
    valid = element.grain_axis in (0, 1, 2)
    _require(valid, element, "grain_axis must be local x, y or z")
    _require(element.kind == "solid" and element.solid_basis == "block",
             element, "only a solid block has a grain_axis")
    _require(resolve_si_material(element.material).category == "wood",
             element, "grain_axis requires wood")


def _validate_dimensions(element: ElementSpec) -> None:
    valid = len(element.dims_m) == 3 and all(
        is_positive(value) for value in element.dims_m
    )
    _require(valid, element, "dims_m must be three positive finite lengths")


def _validate_optional_scales(element: ElementSpec) -> None:
    for name in _OPTIONAL_SCALES:
        value = getattr(element, name)
        _require(value is None or is_positive(value), element,
                 f"{name} must be positive and finite")


def _validate_planform(element: ElementSpec) -> None:
    _require(element.planform in {"rectangular", "circular"}, element,
             f"unknown planform {element.planform!r}")
    owned = element.planform == "rectangular" or element.kind == "plate"
    _require(owned, element, "only a plate has a planform")


def _validate_bases(element: ElementSpec) -> None:
    for name, (choices, owners) in _BASIS_RULES.items():
        value = getattr(element, name)
        _require(value in choices, element, f"unknown {name} {value!r}")
        default = value == choices[0] or element.kind in owners
        _require(default, element, f"only {element.kind} has a {name}")


def _validate_sphere_dimensions(element: ElementSpec) -> None:
    if element.kind != "solid":
        return
    if element.solid_basis != "sphere":
        return
    _require(len(set(element.dims_m)) == 1, element,
             "sphere dims_m must be equal")


def _validate_section_values(element: ElementSpec) -> None:
    dims = element.section_dims_m
    valid = len(dims) == 2 and all(is_positive(value) for value in dims)
    _require(valid, element,
             "section_dims_m must be two positive finite lengths")


def _validate_frame3d_section(element: ElementSpec) -> None:
    if element.kind != "frame3d":
        _require(element.section_dims_m is None, element,
                 "only a frame3d has section_dims_m")
        return
    _require(element.section_dims_m is not None, element,
             "a frame3d needs section_dims_m")
    _validate_section_values(element)


def _validate_kinematic_rules(element: ElementSpec) -> None:
    needed = element.kind in _THICKNESS_KINDS
    _require(not needed or element.thickness_m is not None, element,
             f"a {element.kind} needs thickness_m")
    valid = element.kind != "beam" or element.boundary != "rigid"
    _require(valid, element, "a beam needs a bending boundary")


def _validate_elastic_rules(element: ElementSpec) -> None:
    _require(isinstance(element.elastic_frame, bool), element,
             "elastic_frame must be boolean")
    valid = element.kind == "layer" or element.layer_basis == "shear"
    _require(valid, element, "only a layer has a layer basis")
    owned = element.kind == "frame3d" or not element.elastic_frame
    _require(owned, element, "only a frame3d can be an elastic frame")


def _validate_element_geometry(element: ElementSpec) -> None:
    _require(element.boundary in BOUNDARIES, element,
             f"unknown boundary {element.boundary!r}")
    _validate_dimensions(element)
    _validate_optional_scales(element)
    _validate_kinematic_rules(element)
    _validate_planform(element)
    _validate_bases(element)
    _validate_elastic_rules(element)
    _validate_sphere_dimensions(element)
    _validate_frame3d_section(element)


def _validate_element_ports(element: ElementSpec) -> None:
    seen: set[str] = set()
    for port in element.ports:
        if port.id in seen:
            raise AssemblySpecError(
                f"element {element.id!r}: duplicate port id {port.id!r}"
            )
        seen.add(port.id)
        validate_port(element, port)


def _profile_matches(element: ElementSpec) -> bool:
    profile_type = _PROFILES.get(element.kind)
    return (profile_type is not None
            and isinstance(element.profile, profile_type))


def _validate_profile(element: ElementSpec) -> None:
    if element.profile is None:
        _require(element.kind != "layer", element,
                 "a layer needs a layer profile")
        return
    _require(_profile_matches(element), element,
             f"profile does not belong to {element.kind}")


def _validate_drive_kind(element: ElementSpec) -> None:
    _require(element.kind in _DRIVE_KINDS, element,
             f"a {element.kind} has no point drive")
    _require(element.planform == "rectangular", element,
             "a drive profile needs a rectangular planform")


def _validate_drive(element: ElementSpec) -> None:
    """A point-drive profile belongs to the families that read it."""
    drive = element.drive
    if drive is None:
        return
    _require(isinstance(drive, DriveProfile), element,
             "drive is not a DriveProfile")
    _validate_drive_kind(element)


def _validate_resting(element: ElementSpec) -> None:
    owned = not element.resting or element.kind in {"cap", "shell"}
    _require(owned, element,
             "only a curved shell states a resting boundary")


def _validate_support_pair(element: ElementSpec) -> None:
    values = (element.support_bending_n_m, element.support_areal_mass_kg_m2)
    _require(len({value is None for value in values}) == 1, element,
             "support bending and areal mass go together")


def _validate_support_values(element: ElementSpec) -> None:
    values = (element.support_bending_n_m, element.support_areal_mass_kg_m2)
    for value in values:
        _require(value is None or is_positive(value), element,
                 "support values must be positive and finite")


def _validate_support(element: ElementSpec) -> None:
    """What an element stands on is either unstated or fully stated."""
    _validate_resting(element)
    _validate_support_pair(element)
    _validate_support_values(element)


def _validate_rigid_mass(element: ElementSpec) -> None:
    mass = element.rigid_mass_kg
    if mass is None:
        return
    _require(element.rigid_body, element,
             "a rigid mass needs rigid-body coordinates")
    _require(is_positive(mass), element,
             "rigid mass must be positive and finite")


def _validate_basis_owner(element: ElementSpec) -> None:
    owned = not element.rigid_body or element.kind in _RIGID_KINDS
    _require(owned, element,
             "only a plate or a solid carries rigid-body coordinates")
    _validate_rigid_mass(element)


def _validate_parallel_damping(element: ElementSpec) -> None:
    value = element.parallel_damping_ns_m
    _require(math.isfinite(value) and value >= 0.0, element,
             "parallel damping must be non-negative")


def _validate_structural_scale(element: ElementSpec) -> None:
    scale = element.structural_damping_scale
    _require(math.isfinite(scale) and scale > 0.0, element,
             "structural damping scale must be positive and finite")


def _validate_frame_boundary(element: ElementSpec) -> None:
    if not element.frame_boundary:
        return
    valid = element.kind == "plate" and element.rigid_body
    _require(valid, element, "a frame boundary needs a rigid plate")


def _valid_rim_order(order) -> bool:
    return (isinstance(order, int) and not isinstance(order, bool)
            and order >= 2)


def _validate_rim_owner(element: ElementSpec) -> None:
    _require(element.kind == "plate" and element.planform == "circular",
             element, "only a circular plate has rim orders")


def _validate_rim_orders(element: ElementSpec) -> None:
    if not element.rim_orders:
        return
    _validate_rim_owner(element)
    _require(all(_valid_rim_order(order) for order in element.rim_orders),
             element, "rim orders must be integers >= 2")
    _require(len(set(element.rim_orders)) == len(element.rim_orders),
             element, "rim orders must be unique")


def _validate_section_area(element: ElementSpec) -> None:
    owned = element.section_area_m2 is None or element.kind == "frame"
    _require(owned, element, "only a frame has a section area")


def validate_element(element: ElementSpec) -> None:
    """Run every element-level check in one place."""
    from .validate_face import validate_face

    _validate_element_id(element)
    _validate_element_properties(element)
    _require(element.max_modes >= 1, element, "max_modes must be >= 1")
    _validate_element_geometry(element)
    _validate_element_ports(element)
    _validate_profile(element)
    _validate_drive(element)
    validate_face(element)
    _validate_basis_owner(element)
    validate_vector_traction(element)
    _validate_support(element)
    _validate_rim_orders(element)
    _validate_frame_boundary(element)
    _validate_section_area(element)
    _validate_parallel_damping(element)
    _validate_structural_scale(element)
