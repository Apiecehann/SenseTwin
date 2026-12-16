"""Regressions for causal automatic-contact clocks and current geometry."""
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics import (
    continuous_friction_sources,
)
from sensetwin.sensors.audio.automatic_contact_apply_window import (
    apply_automatic_contact_window,
)
from sensetwin.sensors.audio.automatic_contact_timeline import (
    derive_automatic_contact_timeline,
)
from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_plan import (
    standalone_impact_plan,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, policy, registry,
)
from tests.sensors.audio.test_automatic_contact_acoustics import (
    capture, derive, four_members, four_poses, member, pose, summary,
)
from tests.sensors.audio.test_automatic_contact_apply import (
    artifact, observation,
)


def test_interior_summary_impact_keeps_event_time_frame(tmp_path):
    captures = (capture(0), capture(1, summary(first=5, last=9, absent=5)))
    original = replace(observation((member("A"), member("B"))), events=())
    result, _ = apply_automatic_contact_window(
        original, artifact(tmp_path, captures))
    assert len(result.events) == 1
    strike = result.events[0]
    assert strike.time_s == pytest.approx(DT + 0.005)
    assert tuple(frame.time_s for frame in result.group_object_frames) == (
        pytest.approx((DT + 0.005, 2 * DT)))
    plan = standalone_impact_plan(result, strike)
    assert len(plan.groups) == 1
    assert {item.id for item in plan.groups[0].group.members} == {"A", "B"}


def _two_port_member(name):
    base = member(name)
    element = base.spec.elements[0]
    ports = (element.ports[0], PortSpec(
        "q", "point", (1.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.01))
    refs = ("face.p", "face.q")
    spec = AssemblySpec((replace(element, ports=ports),), (),
                        contact_ports=refs, support_ports=refs)
    return replace(base, spec=spec)


def test_later_port_change_does_not_reject_interior_summary_impact():
    resting = summary(impulse=0.1, speed=0.0, work=0.0, slip=0.0,
                      tangent=(0.0, 0.0, 0.0))
    moved = summary(impulse=0.1, speed=0.0, work=0.0, slip=0.0,
                    tangent=(0.0, 0.0, 0.0), midpoint=(1.0, 0.0, 0.0))
    captures = (capture(0, resting), capture(1, resting),
                capture(2, resting), capture(3, moved))
    event_time = 2 * DT + 0.005
    timeline = derive_automatic_contact_timeline(
        tuple(_two_port_member(name) for name in ("A", "B")), captures,
        registry(), (event_time,), policy(),
        event_aliases={event_time: 3 * DT})
    assert len(timeline.preload_windows) == 1
    window = timeline.preload_windows[0]
    assert window.event_time_s == pytest.approx(3 * DT)
    assert window.end_s == pytest.approx(3 * DT)
    assert not timeline.diagnostics.rejected_events
    assert tuple(pose.time_s for pose in timeline.member_poses) == (
        pytest.approx((3 * DT, 3 * DT)))


@pytest.mark.parametrize("last", (7, 8, 9))
def test_leading_gap_occupied_span_uses_first_contact_clock(last):
    result = derive((capture(0, summary(first=5, last=last, absent=5)),))
    row = result.friction_sources[0]
    assert row.occupied
    assert row.start_s == pytest.approx(0.005)
    assert row.end_s == pytest.approx((last + 1) * DT / 10)
    assert row.start_s < row.end_s
    source = continuous_friction_sources(result.friction_sources)[0]
    assert source.start_s == pytest.approx(row.start_s)
    assert source.end_s == pytest.approx(max(row.end_s, DT))


def test_leading_gap_release_follows_last_occupied_substep():
    result = derive((capture(0, summary(first=5, last=7, absent=5)),),
                    settings=policy(macro_separation_s=0.003))
    occupied = [row for row in result.friction_sources if row.occupied]
    absent = [row for row in result.friction_sources if not row.occupied]
    assert len(occupied) == 1
    assert occupied[0].end_s == pytest.approx(0.008)
    assert len(absent) == 1
    assert absent[0].start_s == pytest.approx(0.008)
    assert absent[0].end_s == pytest.approx(DT)
    assert absent[0].power_w == 0.0


def _a_output(captures, *, reg, scene, settings=None):
    result = derive(captures, reg=reg, scene=scene, settings=settings)
    rows = tuple(row for row in result.friction_sources
                 if row.port_a == "A.face.p")
    sources = tuple(source for source in continuous_friction_sources(rows)
                    if source.port_a == "A.face.p")
    return rows, sources


def _assert_same_sources(left, right):
    assert len(left) == len(right)
    for first, second in zip(left, right):
        for name, value in vars(first).items():
            np.testing.assert_array_equal(value, getattr(second, name))


def test_unrelated_impact_does_not_change_ab_rows_or_source_span():
    reg, scene = four_members()
    alone = (capture(0, summary()),
             capture(1, summary(impulse=0.002, speed=0.0)))
    other = capture(1, summary(impulse=0.002, speed=0.0),
                    summary(shapes=(2, 3), first=5, last=9, absent=5))
    before = _a_output(alone, reg=reg, scene=scene)
    after = _a_output((alone[0], four_poses(other)), reg=reg, scene=scene)
    assert after[0] == before[0]
    _assert_same_sources(after[1], before[1])
    assert len({row.segment_id for row in after[0]}) == 1
    assert len(after[1]) == 1
    assert after[1][0].end_s == pytest.approx(2 * DT)


def test_unrelated_release_does_not_change_ab_rows_or_source_span():
    reg, scene = four_members()
    settings = policy(macro_separation_s=0.015)
    alone = tuple(capture(index, summary()) for index in range(4))
    other = summary(shapes=(2, 3))
    combined = tuple(four_poses(capture(index, summary(), other))
                     if index < 2 else four_poses(alone[index])
                     for index in range(4))
    before = _a_output(alone, reg=reg, scene=scene, settings=settings)
    after = _a_output(combined, reg=reg, scene=scene, settings=settings)
    assert after[0] == before[0]
    _assert_same_sources(after[1], before[1])
    assert len({row.segment_id for row in after[0]}) == 1
    assert len(after[1]) == 1
    assert after[1][0].end_s == pytest.approx(4 * DT)


def test_own_promotion_still_starts_a_new_segment():
    result = derive((capture(0, summary(impulse=0.001, speed=0.0)),
                     capture(1, summary())))
    assert not result.strikes
    assert result.diagnostics["push_onsets"] == 1
    rows = tuple(row for row in result.friction_sources if row.occupied)
    assert len({row.segment_id for row in rows}) == 2
    sources = continuous_friction_sources(rows)
    assert len(sources) == 2
    assert sources[1].start_s == pytest.approx(DT)


def test_rotating_sliding_contact_keeps_current_geometry_and_poses():
    root = 2 ** -0.5
    first = capture(0, summary(midpoint=(1.0, 2.0, 3.0)))
    last = capture(1, summary(
        midpoint=(4.0, 5.0, 6.0), normal=(0.0, 1.0, 0.0),
        tangent=(0.0, 0.0, 0.02)))
    last.event_body_poses = (
        pose(10, (1.0, 0.0, 0.0), (root, 0.0, 0.0, root)),
        pose(11, quaternion=(root, 0.0, 0.0, root)), pose(-1))
    last.contact_body_poses = last.event_body_poses
    result = derive((first, last),
                    settings=policy(capture_radius_m=100.0))
    sources = continuous_friction_sources(result.friction_sources)
    assert len(sources) == 2
    first, last = sources
    assert first.position_world_m[0] == pytest.approx((1, 2, 3))
    assert last.position_world_m[0] == pytest.approx((4, 5, 6))
    assert first.normal[0] == pytest.approx((0, 0, 1))
    assert last.normal[0] == pytest.approx((0, 1, 0))
    assert first.tangential_force_world_n[0] == pytest.approx((-1, 0, 0))
    assert last.tangential_force_world_n[0] == pytest.approx((0, 0, -2))
    assert last.member_a_poses_xyzw[0, :3] == pytest.approx((1, 0, 0))
    assert last.member_a_poses_xyzw[0, 3:] == pytest.approx(
        (root, 0.0, 0.0, root))


def test_multi_shape_aggregation_uses_earliest_contact_geometry():
    base = registry()
    reg = replace(base, shape_members={**base.shape_members, 4: "A"})
    early = summary(shapes=(1, 4), first=0, last=9,
                    midpoint=(0.0, 0.0, 0.0), normal=(0.0, -1.0, 0.0))
    late = summary(first=5, last=9, absent=5, midpoint=(1.0, 2.0, 3.0),
                   normal=(0.0, 1.0, 0.0))
    item = capture(0, early, late)
    rotation = (2 ** -0.5, 0.0, 0.0, 2 ** -0.5)
    item.event_body_poses = (pose(10, quaternion=rotation),
                             pose(11, quaternion=rotation), pose(-1))
    item.contact_body_poses = item.event_body_poses
    settings = policy(capture_radius_m=100.0)
    mapped = map_summary_batch(item, (member("A"), member("B")), reg,
                               settings).rows[0]
    assert mapped.shape_pairs == ((0, 1), (1, 4))
    assert mapped.position_world_m == pytest.approx((0.0, 0.0, 0.0))
    assert mapped.normal_world == pytest.approx((0.0, -1.0, 0.0))
    assert mapped.normal == pytest.approx((0.0, 1.0, 0.0))
    result = derive((item,), reg=reg, settings=settings)
    source = continuous_friction_sources(result.friction_sources)[0]
    assert source.position_world_m[0] == pytest.approx((0.0, 0.0, 0.0))
    assert source.normal[0] == pytest.approx((0.0, -1.0, 0.0))
