"""Unit, representation-safe rotation-matrix conversion on all branches."""
from __future__ import annotations

import math

import pytest

from sensetwin.sensors.audio.automatic_contact_geometry import (
    matrix,
    quaternion_from_matrix,
    rotate,
)

_AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _axis_angle(axis, angle):
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return (
        (t * x * x + c, t * x * y - s * z, t * x * z + s * y),
        (t * x * y + s * z, t * y * y + c, t * y * z - s * x),
        (t * x * z - s * y, t * y * z + s * x, t * z * z + c),
    )


def _assert_roundtrip(rows):
    quaternion = quaternion_from_matrix(rows)
    assert sum(item * item for item in quaternion) == pytest.approx(1.0)
    for column in range(3):
        basis = tuple(float(row == column) for row in range(3))
        expected = tuple(row[column] for row in rows)
        assert rotate(quaternion, basis) == pytest.approx(expected)


@pytest.mark.parametrize("axis", _AXES)
def test_principal_axis_half_turn_is_a_unit_quaternion(axis):
    quaternion = quaternion_from_matrix(_axis_angle(axis, math.pi))
    assert sum(item * item for item in quaternion) == pytest.approx(1.0)
    expected = tuple(axis) + (0.0,)
    assert (quaternion == pytest.approx(expected)
            or quaternion == pytest.approx(tuple(-item for item in expected)))


def test_y_half_turn_does_not_gain_a_spurious_w_component():
    assert quaternion_from_matrix(_axis_angle((0.0, 1.0, 0.0), math.pi)) == (
        pytest.approx((0.0, 1.0, 0.0, 0.0)))


def test_arbitrary_axis_roundtrip_uses_antisymmetric_w_difference():
    length = math.sqrt(14.0)
    rows = _axis_angle((1.0 / length, 2.0 / length, 3.0 / length),
                       math.radians(137.0))
    _assert_roundtrip(rows)
    quaternion = quaternion_from_matrix(rows)
    actual = matrix(quaternion)
    assert all(actual[row][column] == pytest.approx(rows[row][column])
               for row in range(3) for column in range(3))
