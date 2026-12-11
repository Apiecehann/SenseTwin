"""Small vector and rigid-frame operations for automatic contacts."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .automatic_contact_model import (
    FrameTransform, Point, point, quaternion as checked_quaternion,
)

def add(first, second):
    return tuple(a + b for a, b in zip(first, second))


def sub(first, second):
    return tuple(a - b for a, b in zip(first, second))


def scale(value, factor):
    return tuple(item * factor for item in value)


def dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def cross(first, second):
    return (first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0])


def unit(value):
    values = point(value, "direction")
    length = math.sqrt(dot(values, values))
    if length <= 1.0e-12:
        raise ValueError("direction must be non-zero")
    return scale(values, 1.0 / length)


def rotate(quaternion, vector):
    x, y, z, w = quaternion
    v = point(vector, "vector")
    imaginary = (x, y, z)
    twice = scale(cross(imaginary, v), 2.0)
    return add(add(v, scale(twice, w)), cross(imaginary, twice))


def conjugate(quaternion):
    x, y, z, w = quaternion
    return (-x, -y, -z, w)


def multiply(first, second):
    ax, ay, az, aw = first
    bx, by, bz, bw = second
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def matrix(quaternion):
    x, y, z, w = quaternion
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
             2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
             2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w),
             1 - 2 * (x * x + y * y)))


def member_frame(body_pose, transform, frame):
    """Compose body-to-world, body-to-member and world-to-group frames."""
    body_position = point(body_pose.position_world_m, "body position")
    body_rotation = checked_quaternion(body_pose.quaternion_world_xyzw)
    local_to_world = multiply(body_rotation, transform.quaternion_world_xyzw)
    origin = add(body_position, rotate(body_rotation, transform.position_m))
    return frame.point(origin), local_to_world


def quaternion_from_matrix(rows):
    trace = sum(rows[index][index] for index in range(3))
    if trace > 0:
        factor = math.sqrt(trace + 1.0) * 2
        return ((rows[2][1] - rows[1][2]) / factor,
                (rows[0][2] - rows[2][0]) / factor,
                (rows[1][0] - rows[0][1]) / factor, 0.25 * factor)
    index = max(range(3), key=lambda value: rows[value][value])
    next_index, last = (index + 1) % 3, (index + 2) % 3
    factor = math.sqrt(1 + rows[index][index] - rows[next_index][next_index]
                       - rows[last][last]) * 2
    values = [0.0, 0.0, 0.0, 0.0]
    values[index] = 0.25 * factor
    values[3] = (rows[last][next_index] - rows[next_index][last]) / factor
    values[next_index] = (
        rows[index][next_index] + rows[next_index][index]) / factor
    values[last] = (rows[index][last] + rows[last][index]) / factor
    return tuple(values)


@dataclass(frozen=True)
class Port:
    """An authored support port placed in the group frame."""

    name: str
    member_id: str
    position: Point
    normal: Point
    radius: float | None
    local_position: Point
    local_normal: Point
