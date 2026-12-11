"""Validation for local and derived group-frame radiating-face coordinates."""
from __future__ import annotations

from ..sided_kernel import ENVIRONMENTS
from .spec import AssemblySpecError, ElementSpec
from .validate_common import is_unit_vector, is_vector


def validate_face(element: ElementSpec) -> None:
    """Validate the face environment and stated receiver or pose vectors."""
    _validate_environment(element)
    _validate_receiver(element)
    _validate_group_face(element)


def _require(condition: bool, element: ElementSpec, message: str) -> None:
    if not condition:
        raise AssemblySpecError(f"element {element.id!r}: {message}")


def _validate_environment(element: ElementSpec) -> None:
    valid = not element.environment or element.environment in ENVIRONMENTS
    _require(valid, element, f"unknown environment {element.environment!r}")


def _validate_receiver(element: ElementSpec) -> None:
    _require(element.face_receiver is None or is_vector(element.face_receiver),
             element, "face_receiver must be three finite numbers")


def _validate_group_face(element: ElementSpec) -> None:
    for name in ("group_face_position", "group_face_normal",
                 "group_face_receiver"):
        _validate_optional_vector(element, name)
    if element.group_face_normal is not None:
        _require(is_unit_vector(element.group_face_normal), element,
                 "group_face_normal must be a non-zero unit vector")
    _validate_group_rotation(element)


def _validate_group_rotation(element: ElementSpec) -> None:
    value = element.group_face_rotation
    if value is None:
        return
    _require(_rotation_shape(value), element,
             "group_face_rotation must be a 3x3 matrix")
    _require(_orthonormal(value), element,
             "group_face_rotation must be orthonormal")
    _require(element.group_face_position is not None, element,
             "group_face_rotation needs group_face_position")
    _require(_determinant(value) > 0.0, element,
             "group_face_rotation must preserve orientation")


def _rotation_shape(value) -> bool:
    try:
        return (len(value) == 3
                and all(len(row) == 3 for row in value)
                and all(is_vector(row) for row in value))
    except (TypeError, ValueError):
        return False


def _orthonormal(value) -> bool:
    return all(
        _unit_dot(value[i], value[j], i == j)
        for i in range(3) for j in range(3)
    )


def _unit_dot(first, second, same: bool) -> bool:
    wanted = 1.0 if same else 0.0
    dot = sum(float(first[k]) * float(second[k]) for k in range(3))
    return abs(dot - wanted) <= 1.0e-9


def _determinant(value) -> float:
    rows = tuple(tuple(float(item) for item in row) for row in value)
    (a, b, c), (d, e, f), (g, h, i) = rows
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _validate_optional_vector(element: ElementSpec, name: str) -> None:
    value = getattr(element, name)
    _require(value is None or is_vector(value), element,
             f"{name} must be three finite numbers")
