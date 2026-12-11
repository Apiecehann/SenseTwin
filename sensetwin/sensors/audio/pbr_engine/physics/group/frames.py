"""Event-time member frames for automatic contact-group observations."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .model import GroupObject, GroupObjectError

_FRAME_TIME_TOLERANCE_S = 1.0e-9


@dataclass(frozen=True)
class GroupObjectFrame:
    """All group members sampled together at one automatic event time."""

    time_s: float
    objects: tuple[GroupObject, ...]

    def __post_init__(self) -> None:
        _time(self.time_s)
        _objects(self.objects)


def event_objects(frames, base_objects, event_time_s: float,
                  *, auto_measured: bool) -> tuple[GroupObject, ...]:
    """Select an exact event frame, or retain authored objects manually."""
    if not auto_measured:
        return tuple(base_objects)
    objects = _matching_frame(frames, event_time_s)
    _check_members(objects, base_objects)
    return objects


def _matching_frame(frames, event_time_s):
    matching = tuple(frame for frame in frames
                     if _same_time(frame.time_s, event_time_s))
    if len(matching) != 1:
        raise GroupObjectError(
            "An automatic event needs exactly one matching object frame"
        )
    return matching[0].objects


def _check_members(objects, base_objects) -> None:
    expected = {member.id for member in base_objects}
    actual = [member.id for member in objects]
    if len(actual) != len(expected) or set(actual) != expected:
        raise GroupObjectError(
            "An automatic object frame must contain every group member"
        )


def _same_time(first: float, second: float) -> bool:
    return math.isclose(first, second, rel_tol=0.0,
                        abs_tol=_FRAME_TIME_TOLERANCE_S)


def _time(value: float) -> None:
    valid = isinstance(value, (int, float)) and math.isfinite(value)
    if not valid or value < 0.0:
        raise GroupObjectError(
            "A group object frame needs a finite non-negative time"
        )


def _objects(objects) -> None:
    _object_types(objects)
    names = [item.id for item in objects]
    if len(set(names)) != len(names):
        raise GroupObjectError("A group object frame needs unique members")


def _object_types(objects) -> None:
    if not isinstance(objects, tuple):
        raise GroupObjectError("A group object frame needs a tuple of objects")
    if not all(isinstance(item, GroupObject) for item in objects):
        raise GroupObjectError("A group object frame needs GroupObject values")
