"""Bitwise contract for the vectorized three-dimensional rigid field."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_math import (
    rigid_field,
    skew,
)


def _reference(points, length):
    points = np.atleast_2d(points)
    fields = np.zeros((len(points), 3, 6))
    fields[:, :, :3] = np.eye(3)
    for index, point in enumerate(points):
        fields[index, :, 3:] = -skew(point) / length
    return fields


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
@pytest.mark.parametrize("length", [0.3, 2, np.float32(0.3)])
def test_rigid_field_matches_scalar_reference_bitwise(dtype, length):
    rng = np.random.default_rng(20261211)
    points = (rng.normal(size=(128, 3)) * 10).astype(dtype)
    expected = _reference(points, length)
    actual = rigid_field(points, length)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def test_rigid_field_preserves_empty_singleton_and_strided_inputs():
    rng = np.random.default_rng(5)
    cases = (np.empty((0, 3)), [[0.0, 0.0, 0.0]],
             rng.normal(size=(256, 6))[::2, ::2])
    for points in cases:
        expected = _reference(points, 0.3)
        actual = rigid_field(points, 0.3)
        assert actual.tobytes() == expected.tobytes()
