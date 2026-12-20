"""Microphone identity, pose and time-frame contracts for spatial audio."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...microphone_models import MicrophoneModel, resolve_microphone

Point = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
_QUATERNION_TOLERANCE = 1.0e-9


class MicrophoneError(ValueError):
    """A microphone statement that cannot place a listener."""


@dataclass(frozen=True)
class MicrophonePose:
    """One world or binding-local microphone pose in SI units."""

    position: Point = (0.0, 0.0, 0.0)
    quaternion_xyzw: Quaternion = (0.0, 0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        _point(self.position, "microphone position")
        _quaternion(self.quaternion_xyzw)


@dataclass(frozen=True)
class MicrophoneSpec:
    """One named microphone and the frame its configured pose refers to."""

    id: str
    pose: MicrophonePose = field(default_factory=MicrophonePose)
    parent_id: str = ""
    model: MicrophoneModel = resolve_microphone("empirical_reference")

    def __post_init__(self) -> None:
        _name(self.id, "microphone id")
        if not isinstance(self.pose, MicrophonePose):
            raise MicrophoneError("A microphone needs a MicrophonePose")
        if not isinstance(self.model, MicrophoneModel):
            raise MicrophoneError("A microphone needs a resolved model")
        _parent(self.parent_id)


def _parent(value):
    if value:
        _name(value, "microphone parent_id")


@dataclass(frozen=True)
class MicrophoneFrame:
    """One time sample with one resolved pose per declared microphone."""

    time_s: float
    poses: tuple[MicrophonePose, ...]

    def __post_init__(self) -> None:
        _time(self.time_s)
        if not isinstance(self.poses, tuple) or not self.poses:
            raise MicrophoneError("A microphone frame needs a non-empty tuple")
        if not all(isinstance(pose, MicrophonePose) for pose in self.poses):
            raise MicrophoneError(
                "A microphone frame needs MicrophonePose values")


def _name(value: str, where: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise MicrophoneError(f"A {where} must be a non-empty string")
    if value != value.strip() or any(char.isspace() for char in value):
        raise MicrophoneError(f"A {where} cannot contain whitespace")


def _time(value: float) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise MicrophoneError("A microphone frame needs a finite time")
    if value < 0.0:
        raise MicrophoneError("A microphone frame time must be non-negative")


def _point(value: Point, where: str) -> None:
    try:
        values = tuple(float(item) for item in value)
    except (TypeError, ValueError) as error:
        raise MicrophoneError(
            f"A {where} needs three finite numbers") from error
    if len(values) != 3 or not all(math.isfinite(item) for item in values):
        raise MicrophoneError(f"A {where} needs three finite numbers")


def _quaternion_values(value):
    try:
        return tuple(map(float, value))
    except (TypeError, ValueError) as error:
        raise MicrophoneError(
            "A microphone quaternion needs four finite numbers"
        ) from error


def _quaternion(value: Quaternion) -> None:
    values = _quaternion_values(value)
    if len(values) != 4 or not all(map(math.isfinite, values)):
        raise MicrophoneError(
            "A microphone quaternion needs four finite numbers")
    norm = math.sqrt(sum(item * item for item in values))
    if abs(norm - 1.0) > _QUATERNION_TOLERANCE:
        raise MicrophoneError("A microphone quaternion must have unit norm")
