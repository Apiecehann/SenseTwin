"""Event-time member frames for automatic contact-group observations."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from dataclasses import replace
import math

from scipy.spatial.transform import Rotation, Slerp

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
    """Select or interpolate event poses; retain authored objects manually."""
    if not auto_measured:
        return tuple(base_objects)
    objects = _event_frame(frames, event_time_s)
    _check_members(objects, base_objects)
    return objects


def _event_frame(frames, event_time_s):
    _time(event_time_s)
    exact = _exact_objects(frames, event_time_s)
    if exact is not None:
        return exact
    index = bisect_left(frames, event_time_s, key=_frame_time)
    left, right = _adjacent_frames(frames, index)
    fraction = ((event_time_s - left.time_s)
                / (right.time_s - left.time_s))
    frame = GroupObjectFrame(
        event_time_s, _interpolated_objects(left.objects, right.objects,
                                            fraction))
    return frame.objects


def _adjacent_frames(frames, index):
    if index == 0 or index == len(frames):
        raise GroupObjectError(
            "An automatic event needs exactly one matching object frame; "
            "event time is outside its object frames"
        )
    left, right = frames[index - 1], frames[index]
    if left.time_s >= right.time_s:
        raise GroupObjectError("Automatic object frames must be time ordered")
    return left, right


def _exact_objects(frames, event_time_s):
    first = bisect_left(
        frames, event_time_s - _FRAME_TIME_TOLERANCE_S, key=_frame_time)
    stop = bisect_right(
        frames, event_time_s + _FRAME_TIME_TOLERANCE_S, key=_frame_time)
    if first == stop:
        return None
    if stop - first != 1:
        raise GroupObjectError(
            "An automatic event needs exactly one matching object frame"
        )
    return frames[first].objects


def _frame_time(frame):
    return frame.time_s


def _interpolated_objects(left, right, fraction):
    _check_same_members(left, right)
    right_by_id = {member.id: member for member in right}
    return tuple(_interpolated_member(member, right_by_id[member.id], fraction)
                 for member in left)


def _check_same_members(left, right) -> None:
    left_ids = {member.id for member in left}
    right_ids = {member.id for member in right}
    if left_ids != right_ids:
        raise GroupObjectError(
            "Interpolated object frames must contain the same members"
        )


def _interpolated_member(left, right, fraction):
    position = tuple(
        first + fraction * (second - first)
        for first, second in zip(left.pose.position, right.pose.position))
    rotation = _interpolated_rotation(
        left.pose.rotation, right.pose.rotation, fraction)
    return replace(left, pose=replace(left.pose, position=position,
                                      rotation=rotation))


def _interpolated_rotation(left, right, fraction):
    if left is None and right is None:
        return None
    matrices = (_rotation_matrix(left), _rotation_matrix(right))
    rotations = Rotation.from_matrix(matrices)
    matrix = Slerp((0.0, 1.0), rotations)([fraction])[0].as_matrix()
    return tuple(tuple(float(value) for value in row) for row in matrix)


def _rotation_matrix(rotation):
    return Rotation.identity().as_matrix() if rotation is None else rotation


def _check_members(objects, base_objects) -> None:
    expected = {member.id for member in base_objects}
    actual = [member.id for member in objects]
    if len(actual) != len(expected) or set(actual) != expected:
        raise GroupObjectError(
            "An automatic object frame must contain every group member"
        )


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
