"""Structural validation for an assembly spec.

Kept apart from the data classes so the schema file stays a readable
vocabulary and the validation file can be read as one checklist.
"""
from __future__ import annotations

import math

from ..sided_kernel import ENVIRONMENTS
from .spec import (
    AssemblySpec,
    AssemblySpecError,
    BOUNDARIES,
    ELEMENT_KINDS,
    ElementSpec,
    PORT_KINDS,
    PortSpec,
    port_index,
)
from .layer_profile import LayerProfile
from .plate_profile import PlateProfile
from .drive_profile import DriveProfile
from .validate_common import is_positive
from .validate_junctions import validate_junction
from .validate_support import validate_support_ports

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
}

# The families whose point drive is stated by a DriveProfile.
_DRIVE_KINDS = frozenset({"solid", "shell", "cap"})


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
    _validate_line_port(element, port, where)


def _validate_element_identity(element: ElementSpec) -> None:
    if not element.id or not isinstance(element.id, str):
        raise AssemblySpecError("Every element needs a non-empty string id")
    if element.kind not in ELEMENT_KINDS:
        raise AssemblySpecError(
            f"element {element.id!r}: unknown kind {element.kind!r}"
        )
    if not element.material:
        raise AssemblySpecError(
            f"element {element.id!r}: material is required"
        )
    if element.max_modes < 1:
        raise AssemblySpecError(
            f"element {element.id!r}: max_modes must be >= 1"
        )


def _validate_element_geometry(element: ElementSpec) -> None:
    if len(element.dims_m) != 3 or not all(
            is_positive(v) for v in element.dims_m):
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
        if value is not None and not is_positive(value):
            raise AssemblySpecError(
                f"element {element.id!r}: {name} must be positive and finite"
            )
    if (element.kind in {"plate", "shell", "cap", "thick_plate", "wall"}
            and element.thickness_m is None):
        raise AssemblySpecError(
            f"element {element.id!r}: a {element.kind} needs thickness_m"
        )
    if element.planform not in {"rectangular", "circular"}:
        raise AssemblySpecError(
            f"element {element.id!r}: unknown planform {element.planform!r}"
        )
    if element.planform != "rectangular" and element.kind != "plate":
        raise AssemblySpecError(
            f"element {element.id!r}: only a plate has a planform"
        )
    if element.solid_basis not in {"block", "sphere"}:
        raise AssemblySpecError(
            f"element {element.id!r}: unknown solid basis "
            f"{element.solid_basis!r}"
        )
    if element.solid_basis != "block" and element.kind != "solid":
        raise AssemblySpecError(
            f"element {element.id!r}: only a solid has a solid basis"
        )
    if element.beam_basis not in {"bending", "axial"}:
        raise AssemblySpecError(
            f"element {element.id!r}: unknown beam basis "
            f"{element.beam_basis!r}"
        )
    if element.kind == "beam":
        if element.boundary == "rigid":
            raise AssemblySpecError(
                f"element {element.id!r}: a beam needs a bending boundary"
            )
    elif element.beam_basis != "bending":
        raise AssemblySpecError(
            f"element {element.id!r}: only a beam has a beam basis"
        )
    if element.layer_basis not in {"shear", "compression"}:
        raise AssemblySpecError(
            f"element {element.id!r}: unknown layer basis "
            f"{element.layer_basis!r}"
        )
    if element.kind != "layer" and element.layer_basis != "shear":
        raise AssemblySpecError(
            f"element {element.id!r}: only a layer has a layer basis"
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


def _validate_profile(element: ElementSpec) -> None:
    profile = element.profile
    if profile is None:
        if element.kind == "layer":
            raise AssemblySpecError(
                f"element {element.id!r}: a layer needs a layer profile"
            )
        return
    if element.kind == "plate" and isinstance(profile, PlateProfile):
        return
    if element.kind == "layer" and isinstance(profile, LayerProfile):
        return
    raise AssemblySpecError(
        f"element {element.id!r}: profile does not belong to "
        f"{element.kind}"
    )


def _validate_drive(element: ElementSpec) -> None:
    """A point-drive profile belongs to the families that read it."""
    drive = element.drive
    if drive is None:
        return
    if not isinstance(drive, DriveProfile):
        raise AssemblySpecError(
            f"element {element.id!r}: drive is not a DriveProfile"
        )
    if element.kind not in _DRIVE_KINDS:
        raise AssemblySpecError(
            f"element {element.id!r}: a {element.kind} has no point drive"
        )
    if element.planform != "rectangular":
        raise AssemblySpecError(
            f"element {element.id!r}: a drive profile needs a rectangular "
            "planform"
        )


def _is_vector(value) -> bool:
    """Whether a face statement is three finite components."""
    return (len(value) == 3
            and all(math.isfinite(float(v)) for v in value))


def _validate_face(element: ElementSpec) -> None:
    """A face that states its air and its receiver states them once."""
    if element.environment and element.environment not in ENVIRONMENTS:
        raise AssemblySpecError(
            f"element {element.id!r}: unknown environment "
            f"{element.environment!r}"
        )
    if (element.face_receiver is not None
            and not _is_vector(element.face_receiver)):
        raise AssemblySpecError(
            f"element {element.id!r}: face_receiver must be three finite "
            "numbers"
        )


def _validate_basis_owner(element: ElementSpec) -> None:
    """The rigid-body coordinates belong to a plate's Ritz basis."""
    if element.rigid_body and element.kind != "plate":
        raise AssemblySpecError(
            f"element {element.id!r}: only a plate carries rigid-body "
            "coordinates"
        )


def _validate_element(element: ElementSpec) -> None:
    _validate_element_identity(element)
    _validate_element_geometry(element)
    _validate_element_ports(element)
    _validate_profile(element)
    _validate_drive(element)
    _validate_face(element)
    _validate_basis_owner(element)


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
        validate_junction(junction, refs)
    for ref in spec.contact_ports:
        if ref not in refs:
            raise AssemblySpecError(f"Unknown contact port {ref!r}")
    validate_support_ports(spec, refs)
