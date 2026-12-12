"""World-to-group friction tracks use whole-array rigid transforms."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from test_friction_render import _source
from sensetwin.sensors.audio.pbr_engine.core.acoustic_frame import AcousticFrame
from sensetwin.sensors.audio.pbr_engine.render.friction_geometry import (
    group_friction_sources,
)

FRAME = AcousticFrame((1.0, 2.0, 3.0),
                      ((0, -1, 0), (1, 0, 0), (0, 0, 1)))


def _tracked_source():
    source = _source(local=True)
    return replace(source, position_body_m=None, position_member=None,
                   poses_xyzw=None, position_world_m=np.asarray([
                       [1.2, 2.3, 3.4], [1.3, 2.4, 3.5]]))


def test_group_transform_matches_point_and_vector_coordinate_contract():
    source = _tracked_source()
    original = source.position_world_m.copy()
    grouped = group_friction_sources((source,), FRAME)[0]
    expected = np.asarray([FRAME.point(row) for row in original])
    np.testing.assert_allclose(grouped.position_world_m, expected)
    expected_normal = np.asarray([FRAME.vector(row) for row in source.normal])
    np.testing.assert_allclose(grouped.normal, expected_normal)
    expected_force = np.asarray([
        FRAME.vector(row) for row in source.tangential_force_world_n])
    np.testing.assert_allclose(grouped.tangential_force_world_n, expected_force)
    np.testing.assert_array_equal(source.position_world_m, original)


def test_group_transform_never_calls_scalar_frame_methods(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("track transform must remain whole-array")

    monkeypatch.setattr(AcousticFrame, "point", forbidden)
    monkeypatch.setattr(AcousticFrame, "vector", forbidden)
    grouped = group_friction_sources((_tracked_source(),), FRAME)[0]
    assert np.isfinite(grouped.position_world_m).all()
    assert np.isfinite(grouped.member_b_poses_xyzw).all()
    assert grouped.member_b_poses_xyzw[:, 3:].shape == (2, 4)
