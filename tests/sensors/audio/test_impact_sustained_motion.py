"""Sustained passive motion can confirm a directed impact without a delta-v."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.automatic_contact_motion import (
    build_motion_record, build_state_motion_record,
)
from sensetwin.sensors.audio.automatic_contact_runtime_motion import (
    merge_state_pose_motion,
)
from tests.sensors.audio.automatic_contact_fixtures import policy
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    impact_events, moving,
)


def test_constant_passive_normal_motion_emits_push_onset():
    item = moving()
    members = []
    for member in item.member_motion["members"]:
        member["start_v_m_s"] = (0.0, 0.0, 1.0)
        member["end_v_m_s"] = (0.0, 0.0, 1.0)
        member["max_delta_v_m_s"] = 0.0
        members.append(member)
    item.member_motion["members"] = tuple(members)
    events, _ = impact_events(
        item, settings=policy(impact_peak_force_n=1.0))
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_two_pose_finite_difference_preserves_constant_velocity():
    first = {"A": {"position_m": (0.0, 0.0, 0.0),
                   "quaternion_xyzw": (0.0, 0.0, 0.0, 1.0)}}
    second = {"A": {"position_m": (0.0, 0.1, 0.0),
                    "quaternion_xyzw": (0.0, 0.0, 0.0, 1.0)}}
    record = build_motion_record(second, first, 0.1, time_s=0.1)
    assert record.members[0].start_v_m_s == pytest.approx((0.0, 1.0, 0.0))
    assert record.members[0].end_v_m_s == pytest.approx((0.0, 1.0, 0.0))
    assert record.members[0].max_delta_v_m_s == 0.0


def test_pose_motion_never_replaces_stationary_body_state():
    state = {"A": {"v_m_s": (0.0, 0.0, 0.0),
                   "omega_rad_s": (0.0, 0.0, 0.0)}}
    record = build_state_motion_record(state, state, 0.1)
    first = {"A": {"position_m": (0.0, 0.0, 0.0),
                   "quaternion_xyzw": (0.0, 0.0, 0.0, 1.0)}}
    second = {"A": {"position_m": (0.0, 0.1, 0.0),
                    "quaternion_xyzw": (0.0, 0.0, 0.0, 1.0)}}
    posed = build_motion_record(
        second, first, 0.1, time_s=0.1, source="simulator_pose")
    with pytest.warns(RuntimeWarning, match="retaining body state"):
        merged = merge_state_pose_motion(record, posed)
    assert merged is record
    assert merged.source != "simulator_pose"
    assert merged.members[0].end_v_m_s == (0.0, 0.0, 0.0)
