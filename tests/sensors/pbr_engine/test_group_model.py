"""A member is placed in the group frame by a pose, not by its own axes."""
from __future__ import annotations

import math

import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import flat_plate_scene
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObject,
    GroupObjectError,
    ObjectPose,
)


def _quarter_turn():
    return ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def _plate_member(object_id="cup", pose=None):
    return GroupObject(object_id, flat_plate_scene(), mass_kg=0.1,
                       pose=pose or ObjectPose())


def test_an_unstated_pose_is_the_identity():
    pose = ObjectPose()
    assert pose.apply((0.1, -0.2, 0.3)) == (0.1, -0.2, 0.3)
    assert pose.apply_normal((0.0, 0.0, 1.0)) == (0.0, 0.0, 1.0)


def test_a_translation_moves_points_and_leaves_directions():
    pose = ObjectPose(position=(0.0, 0.0, -0.02))
    assert pose.apply((0.1, 0.0, 0.0)) == (0.1, 0.0, -0.02)
    assert pose.apply_normal((0.0, 0.0, 1.0)) == (0.0, 0.0, 1.0)


def test_a_rotation_turns_points_and_directions():
    pose = ObjectPose(rotation=_quarter_turn())
    x, y, z = pose.apply((1.0, 0.0, 0.0))
    assert (x, y, z) == pytest.approx((0.0, 1.0, 0.0))
    assert pose.apply_normal((1.0, 0.0, 0.0)) == pytest.approx((0.0, 1.0, 0.0))


def test_a_rotation_then_a_translation():
    pose = ObjectPose(position=(1.0, 0.0, 0.0), rotation=_quarter_turn())
    assert pose.apply((1.0, 0.0, 0.0)) == pytest.approx((1.0, 1.0, 0.0))


def test_a_mirrored_rotation_is_rejected():
    mirrored = ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(GroupObjectError):
        ObjectPose(rotation=mirrored)


def test_a_scaled_rotation_is_rejected():
    scaled = ((2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(GroupObjectError):
        ObjectPose(rotation=scaled)


def test_a_rotation_row_of_the_wrong_width_is_rejected():
    with pytest.raises(GroupObjectError):
        ObjectPose(rotation=((1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))


def test_a_non_finite_position_is_rejected():
    with pytest.raises(GroupObjectError):
        ObjectPose(position=(0.0, 0.0, math.inf))


def test_a_member_needs_an_id():
    with pytest.raises(GroupObjectError):
        _plate_member(object_id="")


def test_a_member_needs_a_scene_spec():
    with pytest.raises(GroupObjectError):
        GroupObject("cup", object(), mass_kg=0.1)  # type: ignore[arg-type]


def test_a_member_needs_a_positive_mass():
    with pytest.raises(GroupObjectError):
        GroupObject("cup", flat_plate_scene(), mass_kg=0.0)


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_a_member_static_flag_must_be_a_bool(value):
    with pytest.raises(GroupObjectError, match="is_static"):
        GroupObject("cup", flat_plate_scene(), mass_kg=0.1, is_static=value)


def test_a_member_is_dynamic_unless_stated_static():
    assert not _plate_member().is_static
    static = GroupObject("cup", flat_plate_scene(), mass_kg=0.1,
                         is_static=True)
    assert static.is_static is True


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_a_member_actuated_flag_must_be_a_bool(value):
    with pytest.raises(GroupObjectError, match="actuated"):
        GroupObject("cup", flat_plate_scene(), mass_kg=0.1, actuated=value)


def test_a_member_is_not_actuated_unless_stated_actuated():
    assert _plate_member().actuated is False
    actuated = GroupObject("finger", flat_plate_scene(), mass_kg=0.1,
                           actuated=True)
    assert actuated.actuated is True


def test_a_member_weighs_its_own_mass():
    assert _plate_member().weight_n == pytest.approx(0.1 * 9.81)


def test_a_member_centre_moves_with_its_pose():
    member = GroupObject("cup", flat_plate_scene(), mass_kg=0.1,
                         pose=ObjectPose(position=(0.0, 0.0, 0.05)))
    assert member.centre_in_group() == (0.0, 0.0, 0.05)


def test_a_pose_is_hashable_so_a_group_can_be_a_cache_key():
    assert isinstance(hash(ObjectPose(position=(0.0, 0.0, 0.01))), int)
