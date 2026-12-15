"""Automatic event frames interpolate between ordered capture samples."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObjectError,
    GroupObjectFrame,
    ObjectPose,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    event_objects,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_plan import (
    _event_objects,
    standalone_impact_plan,
)

RUN7_EVENT_TIME_S = 15.241166666666666
RUN7_LEFT_TIME_S = 15.233333333333334
RUN7_RIGHT_TIME_S = 15.266666666666667


def _member(object_id, position, rotation=None):
    member = replace(
        cases.member(object_id, position=position), mass_kg=0.3,
        center_m=(0.01, 0.02, 0.03), is_static=object_id == "support",
        pose=ObjectPose(position=position, rotation=rotation))
    return member


def _z_rotation(degrees):
    matrix = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
    return tuple(tuple(float(value) for value in row) for row in matrix)


def _moving_frames():
    left = (_member("A", (0.0, 0.0, 0.0), _z_rotation(0.0)),
            _member("B", (1.0, 2.0, 3.0)))
    right = (_member("B", (3.0, 2.0, 1.0)),
             _member("A", (2.0, 4.0, 6.0), _z_rotation(90.0)))
    return left, right, (GroupObjectFrame(0.0, left),
                         GroupObjectFrame(1.0, right))


def test_exact_frame_is_returned_unchanged():
    left, _, frames = _moving_frames()
    assert event_objects(frames, left, 0.0, auto_measured=True) is left


def test_midpoint_interpolates_position_and_slerp_rotation():
    left, _, frames = _moving_frames()
    placed = event_objects(frames, left, 0.5, auto_measured=True)
    assert placed[0].pose.position == pytest.approx((1.0, 2.0, 3.0))
    expected = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    np.testing.assert_allclose(placed[0].pose.rotation, expected, atol=1e-12)
    assert placed[1].pose.position == pytest.approx((2.0, 2.0, 2.0))
    assert placed[1].pose.rotation is None


def test_interpolation_preserves_member_metadata():
    left, _, frames = _moving_frames()
    placed = event_objects(frames, left, 0.5, auto_measured=True)
    for original, interpolated in zip(left, placed):
        assert interpolated.id == original.id
        assert interpolated.spec is original.spec
        assert interpolated.mass_kg == original.mass_kg
        assert interpolated.center_m == original.center_m
        assert interpolated.is_static == original.is_static


def test_none_rotation_is_identity_during_interpolation():
    left = (_member("A", (0.0, 0.0, 0.0)),)
    right = (_member("A", (1.0, 0.0, 0.0), _z_rotation(90.0)),)
    frames = (GroupObjectFrame(0.0, left), GroupObjectFrame(1.0, right))
    placed = event_objects(frames, left, 0.5, auto_measured=True)
    expected = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    np.testing.assert_allclose(placed[0].pose.rotation, expected, atol=1e-12)


@pytest.mark.parametrize("time_s", [0.0, 1.0])
def test_endpoint_uses_exact_frame(time_s):
    left, right, frames = _moving_frames()
    expected = left if time_s == 0.0 else right
    assert event_objects(frames, left, time_s, auto_measured=True) is expected


@pytest.mark.parametrize(("time_s", "message"), [
    (-0.1, "finite non-negative"),
    (1.1, "outside its object frames"),
])
def test_event_outside_frame_range_is_rejected(time_s, message):
    left, _, frames = _moving_frames()
    with pytest.raises(GroupObjectError, match=message):
        event_objects(frames, left, time_s, auto_measured=True)


def test_interpolation_rejects_member_mismatch():
    left, right, frames = _moving_frames()
    changed = (right[0],)
    frames = (frames[0], GroupObjectFrame(1.0, changed))
    with pytest.raises(GroupObjectError, match="same members"):
        event_objects(frames, left, 0.5, auto_measured=True)


def test_exact_frame_still_checks_base_members():
    left, _, frames = _moving_frames()
    with pytest.raises(GroupObjectError, match="every group member"):
        event_objects(frames, left[:1], 0.0, auto_measured=True)


def test_duplicate_exact_frames_are_rejected():
    left, _, frames = _moving_frames()
    duplicate = (frames[0], GroupObjectFrame(0.0, left), frames[1])
    with pytest.raises(GroupObjectError, match="exactly one"):
        event_objects(duplicate, left, 0.0, auto_measured=True)


def test_manual_mode_retains_authored_objects():
    left, _, _ = _moving_frames()
    assert event_objects((), left, 0.5, auto_measured=False) is left


def test_friction_plan_reuses_event_frame_interpolation():
    left, _, frames = _moving_frames()
    obs = SimpleNamespace(group_object_frames=frames, group_objects=left)
    assert _event_objects(obs, 0.5) == event_objects(
        frames, left, 0.5, auto_measured=True)


def test_run7_event_between_30hz_frames_compiles_isolated_impact():
    support = _member("support", (0.0, 0.0, 0.0))
    specimen = _member("specimen", (1.0, 0.0, 0.0))
    left = (support, specimen)
    right = (replace(support, pose=ObjectPose(position=(0.0, 0.0, 0.1))),
             replace(specimen, pose=ObjectPose(position=(1.0, 0.0, 0.3))))
    frames = (GroupObjectFrame(RUN7_LEFT_TIME_S, left),
              GroupObjectFrame(RUN7_RIGHT_TIME_S, right))
    contact = ContactRecord(
        RUN7_EVENT_TIME_S, "support.block.p0", "specimen.block.p0",
        (0.0, 0.0, -1.0), impulse_ns=0.01, duration_s=0.01,
        peak_force_n=1.0, source="automatic")
    event = DiscreteStrikeEvent(RUN7_EVENT_TIME_S, 0.001, contact=contact)
    obs = SimpleNamespace(group_objects=left, group_object_frames=frames,
                          contact_mu=0.5)
    plan = standalone_impact_plan(obs, event)
    members = {member.id: member for member in plan.groups[0].group.members}
    fraction = ((RUN7_EVENT_TIME_S - RUN7_LEFT_TIME_S)
                / (RUN7_RIGHT_TIME_S - RUN7_LEFT_TIME_S))
    assert members["specimen"].pose.position == pytest.approx(
        (1.0, 0.0, 0.3 * fraction))
    assert plan.groups
