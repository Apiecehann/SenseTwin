"""Rigid coordinate transforms between world and acoustic group space."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, TypeAlias

Vector3: TypeAlias = tuple[float, float, float]
Rotation3: TypeAlias = tuple[Vector3, Vector3, Vector3]

IDENTITY_ROTATION: Rotation3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class AcousticFrame:
    """Map world points and vectors into one acoustic group's coordinates."""

    origin_world_m: Vector3 = (0.0, 0.0, 0.0)
    world_to_group_rotation: Rotation3 = IDENTITY_ROTATION

    def __post_init__(self) -> None:
        origin = _vector(self.origin_world_m, "origin_world_m")
        object.__setattr__(self, "origin_world_m", origin)
        rotation = _rotation(self.world_to_group_rotation)
        object.__setattr__(self, "world_to_group_rotation", rotation)

    @classmethod
    def from_record(cls, record) -> AcousticFrame | None:
        """Build a validated frame from a portable record, if present."""
        if record is None:
            return None
        rotation = _record_field(record, "world_to_group_rotation")
        values = {"origin_world_m": tuple(
            _record_field(record, "origin_world_m"))}
        if rotation is not None:
            values["world_to_group_rotation"] = tuple(
                tuple(row) for row in rotation)
        return cls(**values)

    def point(self, world_point) -> Vector3:
        """Transform a world position; translation is included."""
        relative = _relative(self.origin_world_m, world_point)
        return self.vector(relative)

    def vector(self, world_vector) -> Vector3:
        """Rotate a world vector without applying translation."""
        return _matvec(self.world_to_group_rotation, world_vector)


def _record_field(record, name: str):
    if isinstance(record, Mapping):
        return record[name]
    return getattr(record, name)


def _vector(value, name: str) -> Vector3:
    result = _numeric_vector(value, name)
    if len(result) != 3 or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} must contain three finite numbers")
    return result


def _numeric_vector(value, name: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must contain three finite numbers")
    try:
        return tuple(float(item) for item in value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain three finite numbers") from error


def _rotation(value) -> Rotation3:
    rows = _rotation_rows(value)
    if len(rows) != 3:
        raise ValueError("world_to_group_rotation must be a 3x3 rotation")
    if not _orthonormal(rows):
        raise ValueError("world_to_group_rotation must be orthonormal")
    _require_orientation(rows)
    return rows


def _rotation_rows(value) -> tuple[Vector3, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError("world_to_group_rotation must be a 3x3 rotation")
    try:
        return tuple(_vector(row, "world_to_group_rotation") for row in value)
    except TypeError as error:
        raise ValueError(
            "world_to_group_rotation must be a 3x3 rotation"
        ) from error


def _require_orientation(rows: Rotation3) -> None:
    if _determinant(rows) <= 0.0:
        raise ValueError("world_to_group_rotation must preserve orientation")


def _orthonormal(rows: Rotation3) -> bool:
    return all(
        math.isclose(
            sum(first * second for first, second in zip(left, right)),
            float(row == column),
            rel_tol=0.0,
            abs_tol=1.0e-6,
        )
        for row, left in enumerate(rows)
        for column, right in enumerate(rows)
    )


def _determinant(rows: Rotation3) -> float:
    a, b, c = rows
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _relative(origin: Vector3, value) -> Vector3:
    point = _vector(value, "point")
    return tuple(item - base for item, base in zip(point, origin))


def _matvec(rotation: Rotation3, value) -> Vector3:
    vector = _vector(value, "vector")
    return tuple(
        sum(item * component for item, component in zip(row, vector))
        for row in rotation
    )
