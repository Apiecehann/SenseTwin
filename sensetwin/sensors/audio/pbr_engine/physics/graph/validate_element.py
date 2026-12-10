"""One element's checklist: kind, geometry, ports, profiles and supports.

Kept apart from the spec-level validation so each file stays a readable
checklist of one object's structural rules. One port's own rules live in
``validate_port``.
"""
from __future__ import annotations

import math

from ..sided_kernel import ENVIRONMENTS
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

# The families whose point drive is stated by a DriveProfile.
_DRIVE_KINDS = frozenset({"solid", "shell", "cap"})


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
                        ("modal_mass_kg", element.modal_mass_kg),
                        ("section_area_m2", element.section_area_m2)):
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
        validate_port(element, port)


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


def _validate_support(element: ElementSpec) -> None:
    """What an element stands on is either unstated or fully stated."""
    if element.resting and element.kind not in {"cap", "shell"}:
        raise AssemblySpecError(
            f"element {element.id!r}: only a curved shell states a resting "
            "boundary"
        )
    values = (element.support_bending_n_m, element.support_areal_mass_kg_m2)
    stated = [value is not None for value in values]
    if any(stated) and not all(stated):
        raise AssemblySpecError(
            f"element {element.id!r}: support bending and areal mass go "
            "together"
        )
    for value in values:
        if value is not None and not is_positive(value):
            raise AssemblySpecError(
                f"element {element.id!r}: support values must be positive "
                "and finite"
            )


def _validate_basis_owner(element: ElementSpec) -> None:
    """The rigid-body coordinates belong to a plate or a solid's basis."""
    if element.rigid_body and element.kind not in {"plate", "solid"}:
        raise AssemblySpecError(
            f"element {element.id!r}: only a plate or a solid carries "
            "rigid-body coordinates"
        )
    if element.rigid_mass_kg is not None:
        if not element.rigid_body:
            raise AssemblySpecError(
                f"element {element.id!r}: a rigid mass needs rigid-body "
                "coordinates"
            )
        if not element.rigid_mass_kg > 0.0:
            raise AssemblySpecError(
                f"element {element.id!r}: rigid mass must be positive"
            )


def _validate_parallel_damping(element: ElementSpec) -> None:
    value = element.parallel_damping_ns_m
    if not math.isfinite(value) or value < 0.0:
        raise AssemblySpecError(
            f"element {element.id!r}: parallel damping must be non-negative"
        )


def _validate_structural_scale(element: ElementSpec) -> None:
    scale = element.structural_damping_scale
    if not math.isfinite(scale) or scale <= 0.0:
        raise AssemblySpecError(
            f"element {element.id!r}: structural damping scale must be "
            "positive and finite"
        )


def _validate_frame_boundary(element: ElementSpec) -> None:
    if not element.frame_boundary:
        return
    if element.kind != "plate" or not element.rigid_body:
        raise AssemblySpecError(
            f"element {element.id!r}: a frame boundary needs a rigid plate"
        )


def _valid_rim_order(order) -> bool:
    return (isinstance(order, int) and not isinstance(order, bool)
            and order >= 2)


def _validate_rim_orders(element: ElementSpec) -> None:
    if not element.rim_orders:
        return
    if element.kind != "plate" or element.planform != "circular":
        raise AssemblySpecError(
            f"element {element.id!r}: only a circular plate has rim orders"
        )
    if not all(_valid_rim_order(order) for order in element.rim_orders):
        raise AssemblySpecError(
            f"element {element.id!r}: rim orders must be integers >= 2"
        )
    if len(set(element.rim_orders)) != len(element.rim_orders):
        raise AssemblySpecError(
            f"element {element.id!r}: rim orders must be unique"
        )


def _validate_section_area(element: ElementSpec) -> None:
    if (element.section_area_m2 is not None
            and element.kind != "frame"):
        raise AssemblySpecError(
            f"element {element.id!r}: only a frame has a section area"
        )


def validate_element(element: ElementSpec) -> None:
    """Run every element-level check in one place."""
    _validate_element_identity(element)
    _validate_element_geometry(element)
    _validate_element_ports(element)
    _validate_profile(element)
    _validate_drive(element)
    _validate_face(element)
    _validate_basis_owner(element)
    _validate_support(element)
    _validate_rim_orders(element)
    _validate_frame_boundary(element)
    _validate_section_area(element)
    _validate_parallel_damping(element)
    _validate_structural_scale(element)
