"""Nested posed-frame parity for moving retarded geometry."""
from __future__ import annotations

import numpy as np

from test_moving_geometry_warp import _problem, native_batch
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_geometry_warp, radiation_moving_geometry_warp as moving,
)
from sensetwin.sensors.audio.pbr_engine.physics.aperture_pose import (
    PosedAperture, _PosedTrackGeometry,
)


def _nested_problem():
    base_problem = _problem()
    first = PosedAperture(None, np.array([[0.0, -1.0, 0.0],
                                         [1.0, 0.0, 0.0],
                                         [0.0, 0.0, 1.0]]),
                          np.array([0.3, -0.2, 0.1]), None, None)
    second = PosedAperture(None, np.diag([-1.0, 1.0, -1.0]),
                           np.array([-0.4, 0.5, 0.2]), None, None)
    nested = _PosedTrackGeometry(
        second, _PosedTrackGeometry(first, base_problem[4]))
    sampler = base_problem[3]

    def receiver_at(values):
        local = sampler(values) @ first.rotation.T + first.translation
        return local @ second.rotation.T + second.translation

    receivers = receiver_at(base_problem[2])
    return base_problem, (base_problem[0], receivers, base_problem[2],
                          receiver_at, nested)


def test_nested_posed_geometry_matches_base_cpu(native_batch):
    base, nested = _nested_problem()
    with moving.native_batch_scope(native_batch):
        actual = moving.moving_distance(*nested[:4], 1000.0, nested[4])
    expected = radiation_geometry_warp.cpu_tracked_distance(
        *base[:4], 1000.0, base[4])
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


def test_nested_posed_explicit_numpy_matches_base_cpu():
    base, nested = _nested_problem()
    actual = moving.dispatch_moving_distance(
        *nested[:4], 1000.0, nested[4], backend="numpy")
    expected = radiation_geometry_warp.cpu_tracked_distance(
        *base[:4], 1000.0, base[4])
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
