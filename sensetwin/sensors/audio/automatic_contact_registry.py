"""Validated explicit Newton-to-acoustic identity mappings."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from .automatic_contact_model import (
    AutomaticContactDiagnostics, FrameTransform, identifier,
)


@dataclass(frozen=True)
class ContactIdentityRegistry:
    """Scene-owned identity maps; no names are inspected or inferred."""

    shape_members: Mapping[int, str]
    body_members: Mapping[int, str]
    external_shapes: frozenset[int]
    ignored_shapes: frozenset[int]
    external_radii_m: Mapping[int, float]
    body_to_member: Mapping[str, FrameTransform]

    def __post_init__(self) -> None:
        _ids(self.shape_members, "shape_members")
        _ids(self.body_members, "body_members")
        _shape_sets(self.external_shapes, self.ignored_shapes)
        _radii(self.external_shapes, self.external_radii_m)
        _transforms(self.body_to_member, self.body_members)


def _ids(values, name):
    for key, value in values.items():
        _identity(key, value, name)


def _identity(key, value, name):
    if type(key) is not int:
        raise ValueError(f"{name} keys must be integer ids")
    if value != -1:
        identifier(value, f"{name} member")


def _shape_sets(external, ignored):
    _integer_shapes("external_shapes", external)
    _integer_shapes("ignored_shapes", ignored)
    if external & ignored:
        raise ValueError("external and ignored shapes overlap")


def _integer_shapes(name, values):
    if not all(type(value) is int for value in values):
        raise ValueError(f"{name} must contain integer shape ids")


def _radii(external, radii):
    for shape, radius in radii.items():
        _radius(shape, radius)
    _external_coverage(external, radii)


def _radius(shape, radius):
    if type(shape) is not int or not _positive_radius(radius):
        raise ValueError("external radii must be positive by shape id")


def _positive_radius(radius):
    if radius is None:
        return True
    return math.isfinite(radius) and radius > 0


def _external_coverage(external, radii):
    for shape in external:
        if shape not in radii:
            raise ValueError(f"external shape {shape} has no radius")


def _transforms(transforms, body_members):
    _member_coverage(transforms, body_members)
    for member, transform in transforms.items():
        identifier(member, "body_to_member member")
        if not isinstance(transform, FrameTransform):
            raise ValueError("body_to_member values must be FrameTransform")


def _member_coverage(transforms, body_members):
    members = set(body_members.values()) - {-1}
    if set(transforms) != members:
        raise ValueError(
            "body_to_member must cover exactly the acoustic members")


def diagnostics(evidence=()):
    values = tuple(evidence)
    return AutomaticContactDiagnostics(
        unresolved_shapes=tuple(sorted({shape for item in values
                                        for shape in item.unresolved_shapes})),
        ignored_contacts=tuple(sorted({pair for item in values
                                       for pair in item.ignored_contacts})),
        unsupported_contacts=tuple(sorted({
            text for item in values for text in item.unsupported_contacts})))
