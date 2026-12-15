"""Group vocabulary: a member, its pose, and the contact set around it.

A group is several objects solved together. This module owns the records
that statement needs before any mode is solved: the pose that places a
member in the group frame, the member itself, a load declared at its
boundary, one sustained contact with the load its pre-solve found, and the
contact set that groups several members. It carries no physics beyond
weighing a member and placing a point.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .external import ActiveSupport

from ...core.constants import STANDARD_GRAVITY
from ..graph.spec import AssemblySpec
from .statics import AppliedLoad, StaticSolution

Point = tuple[float, float, float]
Rotation = tuple[Point, Point, Point]

_ORTHONORMAL_TOLERANCE = 1.0e-9


class GroupObjectError(ValueError):
    """A member that cannot be placed in a group."""


class ContactGeometryError(GroupObjectError):
    """A bound point or area contact fails its geometric contract."""


@dataclass(frozen=True)
class ObjectPose:
    """Where a member sits in the group frame: a translation and a rotation.

    The rotation is a row-major 3x3 matrix in the member's own axes, so a
    scene can state an upright object, a turned one or a tilted one, and the
    group measures every port through the same transform. No rotation means
    the member's axes are the group's.
    """

    position: Point = (0.0, 0.0, 0.0)
    rotation: Rotation | None = None

    def __post_init__(self) -> None:
        _check_point(self.position, "pose position")
        if self.rotation is not None:
            _check_rotation(self.rotation)

    def apply(self, point: Point) -> Point:
        """A member point in the group frame."""
        return _translated(_rotated(self.rotation, point), self.position)

    def apply_normal(self, normal: Point) -> Point:
        """A member direction in the group frame."""
        return _rotated(self.rotation, normal)


@dataclass(frozen=True)
class GroupObject:
    """One member: its identity, its scene, its mass and its place.

    The mass is what the pre-solve weighs; the centre is where that weight
    acts in the member's own frame, and the pose moves it into the group.
    """

    id: str
    spec: AssemblySpec
    mass_kg: float
    pose: ObjectPose = field(default_factory=ObjectPose)
    center_m: Point = (0.0, 0.0, 0.0)
    is_static: bool = False
    actuated: bool = False

    def __post_init__(self) -> None:
        _check_id(self.id)
        if not isinstance(self.spec, AssemblySpec):
            raise GroupObjectError("A group member needs an assembly spec")
        _check_mass(self.mass_kg)
        _check_point(self.center_m, "member centre of mass")
        _check_bool(self.is_static, "member is_static")
        _check_bool(self.actuated, "member actuated")

    @property
    def weight_n(self) -> float:
        """The member's weight, as the pre-solve weighs it."""
        return self.mass_kg * STANDARD_GRAVITY

    def centre_in_group(self) -> Point:
        """The member's centre of mass in the group frame."""
        return self.pose.apply(self.center_m)


@dataclass(frozen=True)
class BoundaryLoad:
    """A declared force on one member port, in the group frame.

    A gripper, a rope or a spring is an input to the pre-solve, never an
    unknown: the contact reactions are what the solve finds.
    """

    port: str
    force_n: Point

    def __post_init__(self) -> None:
        if not isinstance(self.port, str) or not self.port:
            raise GroupObjectError("A boundary load needs a port")
        _check_point(self.force_n, "boundary load force")


@dataclass(frozen=True)
class GroupContact:
    """One sustained contact, with the load its pre-solve found.

    The load is the normal force the contact carries and the radius is the
    pair curvature its two faces state. Together they linearize the contact
    into the junction that changes the group's modes.
    """

    port_a: str
    port_b: str
    position_m: Point
    load_n: float
    radius_m: float | None
    line_stiffness_n_m2: float | None = None
    kind: str = "contact"
    tangential_stiffness_n_m: float = 0.0
    tangential_damping_ns_m: float = 0.0

    def __post_init__(self) -> None:
        _check_id(self.port_a)
        _check_id(self.port_b)
        _check_point(self.position_m, "contact position")
        _check_positive(self.load_n, "contact load")
        if self.line_stiffness_n_m2 is None:
            _check_positive(self.radius_m, "contact radius")
        elif self.radius_m is not None:
            _check_positive(self.radius_m, "contact radius")
        validate_tangential(self.tangential_stiffness_n_m,
                            self.tangential_damping_ns_m, "contact")


@dataclass(frozen=True)
class Group:
    """One contact set: its members, the contacts between them, its loads.

    ``sliding`` records that the pre-solve's friction budget was outrun, so
    the group states that it does not hold instead of pretending it does.
    """

    id: str
    members: tuple[GroupObject, ...]
    contacts: tuple[GroupContact, ...] = ()
    loads: tuple[AppliedLoad, ...] = ()
    sliding: bool = False
    statics: StaticSolution | None = None
    supports: tuple[ActiveSupport, ...] = ()

    def __post_init__(self) -> None:
        _check_id(self.id)
        if not self.members:
            raise GroupObjectError("A group needs at least one member")
        names = [member.id for member in self.members]
        if len(set(names)) != len(names):
            raise GroupObjectError("A group's members need unique ids")


def validate_tangential(stiffness: float, damping: float, where: str) -> None:
    """A slipping-contact tangent is either absent or finite and dissipative."""
    values = (stiffness, damping)
    if not all(isinstance(value, (int, float)) and math.isfinite(value)
               and value >= 0.0 for value in values):
        raise GroupObjectError(f"A {where} tangent must be finite/non-negative")
    if bool(stiffness) != bool(damping):
        raise GroupObjectError(f"A {where} tangent needs stiffness and damping")


def _check_positive(value: float, where: str) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GroupObjectError(f"A {where} must be a finite number")
    if value <= 0.0:
        raise GroupObjectError(f"A {where} must be positive")


def _check_id(value: str) -> None:
    if not isinstance(value, str) or not value:
        raise GroupObjectError("An id must be a non-empty string")


def _check_mass(value: float) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GroupObjectError("A group member needs a finite mass")
    if value <= 0.0:
        raise GroupObjectError("A group member needs a positive mass")


def _check_bool(value: bool, where: str) -> None:
    if type(value) is not bool:
        raise GroupObjectError(f"A {where} must be a bool")


def _check_point(point, where: str) -> None:
    values = _floats(point, where)
    if len(values) != 3:
        raise GroupObjectError(f"A {where} needs three finite numbers")


def _floats(values, where: str) -> tuple[float, ...]:
    try:
        out = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise GroupObjectError(
            f"A {where} needs finite numbers"
        ) from error
    if not all(math.isfinite(value) for value in out):
        raise GroupObjectError(f"A {where} needs finite numbers")
    return out


def _check_rotation(rotation: Rotation) -> None:
    rows = _rows(rotation)
    _check_orthonormal(rows)
    if _determinant(rows) <= 0.0:
        raise GroupObjectError("A pose rotation must not mirror the member")


def _check_orthonormal(rows: tuple[Point, ...]) -> None:
    for first in range(3):
        for second in range(3):
            _check_pair(rows[first], rows[second], first == second)


def _rows(rotation) -> tuple[Point, ...]:
    if len(rotation) != 3:
        raise GroupObjectError("A pose rotation needs three rows")
    rows = tuple(_floats(row, "pose rotation row") for row in rotation)
    _check_row_lengths(rows)
    return rows


def _check_row_lengths(rows: tuple[Point, ...]) -> None:
    for row in rows:
        if len(row) != 3:
            raise GroupObjectError("A pose rotation row needs three numbers")


def _check_pair(first: Point, second: Point, same: bool) -> None:
    wanted = 1.0 if same else 0.0
    dot = sum(a * b for a, b in zip(first, second))
    if abs(dot - wanted) > _ORTHONORMAL_TOLERANCE:
        raise GroupObjectError("A pose rotation must be orthonormal")


def _determinant(rows: tuple[Point, ...]) -> float:
    (a, b, c), (d, e, f), (g, h, i) = rows
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _rotated(rotation: Rotation | None, vector: Point) -> Point:
    values = _floats(vector, "vector")
    if len(values) != 3:
        raise GroupObjectError("A vector needs three finite numbers")
    if rotation is None:
        return values
    return tuple(
        sum(rotation[row][column] * values[column] for column in range(3))
        for row in range(3)
    )


def _translated(point: Point, offset: Point) -> Point:
    return tuple(value + shift for value, shift in zip(point, offset))
