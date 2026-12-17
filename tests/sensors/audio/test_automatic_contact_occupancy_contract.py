"""Version-4 occupancy unions, representative strikes, and segmentation."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.automatic_contact_timeline import (
    derive_automatic_contact_timeline,
)
from tests.sensors.audio.automatic_contact_fixtures import DT, objects, policy
from tests.sensors.audio.test_automatic_contact_acoustics import (
    sticky_scene, summary,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    motion_record,
)
from tests.sensors.audio.automatic_contact_v4_fixtures import (
    capture, derive, extra_registry, measured, motion_member, run,
)


def test_complementary_shape_pairs_union_without_internal_release():
    early = measured(0b0000011111, count=10)
    late = measured(0b1111100000, shapes=(1, 4), normal=(0.0, 0.0, -1.0),
                    count=10)
    result = derive((capture(0, (early, (run(early),)),
                             (late, (run(late),))),),
                    reg=extra_registry())
    assert len(result.strikes) == 1
    occupied = [row for row in result.friction_sources if row.occupied]
    assert len(occupied) == 1
    assert occupied[0].end_s - occupied[0].start_s == pytest.approx(DT)
    assert not any(not row.occupied for row in result.friction_sources)


def test_strike_uses_earliest_representative_geometry_and_impulse():
    early = measured(0b0000001111, impulse=0.1, speed=1.0, count=10)
    late = measured(0b1111100000, impulse=0.2, shapes=(1, 4), speed=9.0,
                    midpoint=(1.0, 2.0, 3.0), normal=(0.0, 0.0, -1.0),
                    count=10)
    motion = {"time_s": DT, "source": "measured", "members": tuple(
        motion_member(name, 1.0) for name in ("A", "B"))}
    result = derive((capture(0, (early, (run(early, impulse=0.1),)),
                             (late, (run(late, impulse=0.2),)),
                             member_motion=motion),),
                    reg=extra_registry(), settings=policy(capture_radius_m=4))
    strike = result.strikes[0]
    assert strike.time_s == pytest.approx(0.0)
    assert strike.position_m == pytest.approx((0.0, 0.0, 0.0))
    assert strike.contact.impulse_ns == pytest.approx(0.1)
    assert strike.v_impact_m_s == pytest.approx(1.0)
    assert strike.energy_j == pytest.approx(0.05)
    assert strike.contact.duration_s == pytest.approx(0.001)


def test_same_earliest_substep_geometry_conflict_is_rejected():
    first = measured(0b1111)
    second = measured(0b1111, shapes=(1, 4), midpoint=(1.0, 0.0, 0.0),
                      normal=(0.0, 0.0, -1.0))
    with pytest.raises(ValueError, match="conflicting geometry"):
        derive((capture(0, (first, (run(first),)),
                        (second, (run(second),))),),
               reg=extra_registry(), settings=policy(capture_radius_m=2))


def test_same_earliest_substep_sums_representative_impulse():
    first = measured(0b1111, impulse=0.01)
    second = measured(0b1111, impulse=0.02, shapes=(1, 4),
                      normal=(0.0, 0.0, -1.0))
    item = capture(0, (first, (run(first, impulse=0.01),)),
                   (second, (run(second, impulse=0.02),)))
    item.member_motion = motion_record(0.15)
    result = derive((item,), reg=extra_registry())
    assert result.strikes[0].contact.impulse_ns == pytest.approx(0.03)


def test_summary_mapping_rejects_multiple_unique_port_candidates():
    scene = sticky_scene()
    item = capture(0, (summary(midpoint=(0.5, 0.0, 0.0)),
                       (run(summary(midpoint=(0.5, 0.0, 0.0))),)))
    with pytest.raises(ValueError, match="support-port pairs"):
        map_summary_batch(item, scene, extra_registry(),
                          policy(capture_radius_m=0.6))


def test_same_member_pair_retains_multiple_port_pairs_in_one_capture():
    first = measured(0b1111)
    second = measured(0b1111, shapes=(1, 4), midpoint=(1.0, 0.0, 0.0),
                      normal=(0.0, 0.0, -1.0))
    item = capture(0, (first, (run(first),)), (second, (run(second),)))
    mapped = map_summary_batch(
        item, sticky_scene(), extra_registry(), policy()).rows
    assert [(row.port_a, row.port_b) for row in mapped] == [
        ("A.face.p", "B.face.p"), ("A.face.q", "B.face.q")]
    assert [(row.impact_candidates[0].port_a,
             row.impact_candidates[0].port_b) for row in mapped] == [
        ("A.face.p", "B.face.p"), ("A.face.q", "B.face.q")]


def test_summary_low_force_releases_without_absence():
    low = summary(impulse=0.005, speed=0.0)
    captures = []
    for index in range(3):
        current = summary(speed=0.0) if index == 0 else low
        item = capture(index, (current, (run(current),)))
        captures.append(item)
    timeline = derive_automatic_contact_timeline(
        objects(), captures, extra_registry(), (), policy(
            establish_force_n=1.0, min_duration_s=DT,
            release_force_n=1.0, release_duration_s=DT))
    assert len(timeline.spans) == 1
    assert timeline.spans[0].end_s == pytest.approx(2 * DT)


def test_frozen_pose_drift_thresholds_are_configurable():
    scene = sticky_scene()
    first = capture(0, (summary(midpoint=(0.0, 0.0, 0.0)),
                        (run(summary(midpoint=(0.0, 0.0, 0.0))),)))
    moved = capture(1, (summary(midpoint=(0.01, 0.0, 0.0)),
                        (run(summary(midpoint=(0.01, 0.0, 0.0))),)))
    strict = derive((first, moved), scene=scene, settings=policy(
        capture_radius_m=0.02, graph_position_drift_m=0.001))
    loose = derive((first, moved), scene=scene, settings=policy(
        capture_radius_m=0.02, graph_position_drift_m=0.02))
    assert len({row.segment_id for row in strict.friction_sources}) == 2
    assert len({row.segment_id for row in loose.friction_sources}) == 1
