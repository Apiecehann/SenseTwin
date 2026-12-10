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


def _validate_optional_vector(element: ElementSpec, name: str) -> None:
    value = getattr(element, name)
    _require(value is None or is_vector(value), element,
             f"{name} must be three finite numbers")
