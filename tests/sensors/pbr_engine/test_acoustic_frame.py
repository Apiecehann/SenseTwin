"""World/group coordinate contract shared by acoustic core consumers."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import math

import pytest

from sensetwin.sensors.audio.pbr_engine.core.acoustic_frame import AcousticFrame
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)

ROTATION_Z_90 = ((0, -1, 0), (1, 0, 0), (0, 0, 1))


def test_observation_frame_defaults_to_identity_by_absence():
    observation = CausalSceneObservation("group_impact", 0.1, 4800, 0)
    assert observation.acoustic_frame is None
    assert AcousticFrame().point((1, 2, 3)) == (1, 2, 3)
    assert AcousticFrame().vector((1, 2, 3)) == (1, 2, 3)


def test_point_and_vector_transforms_keep_translation_distinct():
    frame = AcousticFrame((1.0, 2.0, 3.0), ROTATION_Z_90)
    assert frame.point((1, 2, 3)) == pytest.approx((0, 0, 0))
    assert frame.point((2, 2, 3)) == pytest.approx((0, 1, 0))
    assert frame.vector((1, 0, 0)) == pytest.approx((0, 1, 0))
    assert frame.vector((2, 2, 3)) == pytest.approx((-2, 2, 3))


def test_frame_is_immutable_and_normalizes_numeric_records():
    frame = AcousticFrame([1, 2, 3], [list(row) for row in ROTATION_Z_90])
    assert frame.origin_world_m == (1.0, 2.0, 3.0)
    assert isinstance(frame.world_to_group_rotation[0], tuple)
    with pytest.raises(FrozenInstanceError):
        frame.origin_world_m = (0.0, 0.0, 0.0)


@pytest.mark.parametrize("origin", (
    (math.nan, 0, 0),
    (0, math.inf, 0),
    (0, 0),
    (0, 0, 0, 0),
    "000",
))
def test_origin_requires_three_finite_numbers(origin):
    with pytest.raises(ValueError, match="origin_world_m"):
        AcousticFrame(origin)


@pytest.mark.parametrize("rotation", (
    ((2, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((1, 0, 0), (0, 1, 0)),
    ((1, 0, 0), (0, math.nan, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, 1, 0), (0, 0, 1)),
))
def test_rotation_must_be_finite_orthonormal_and_oriented(rotation):
    with pytest.raises(ValueError, match="world_to_group_rotation"):
        AcousticFrame(world_to_group_rotation=rotation)


@pytest.mark.parametrize("method,value", (
    ("point", (math.inf, 0, 0)),
    ("vector", (0, 0)),
    ("vector", "000"),
))
def test_transform_inputs_require_three_finite_numbers(method, value):
    with pytest.raises(ValueError, match="finite numbers"):
        getattr(AcousticFrame(), method)(value)
