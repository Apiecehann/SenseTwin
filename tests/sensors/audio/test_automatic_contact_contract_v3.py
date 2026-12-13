"""Schema-v3 occupancy, representative strike, and segmentation contracts."""
from __future__ import annotations

from dataclasses import replace

import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.automatic_contact_model import PairAcousticSummary
from sensetwin.sensors.audio.automatic_contact_timeline import (
    derive_automatic_contact_timeline,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, objects, policy, registry,
)
from tests.sensors.audio.test_automatic_contact_acoustics import (
    capture, derive, sticky_scene, summary,
)


def _exact(*, shapes=(0, 1), bits=0b11111, impulse=0.02, first=0.0,
           midpoint=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), speed=1.0):
    occupied = bits.bit_count()
    first_index = (bits & -bits).bit_length() - 1
    last_index = bits.bit_length() - 1
    return PairAcousticSummary(
        0, *shapes, 10, occupied, first_index, last_index, _absence(bits),
        impulse, (0.01, 0.0, 0.0), 0.01, 0.01, speed, midpoint, normal,
        occupancy_packed_bits=bits, first_contact_normal_impulse_ns=first)


def _absence(bits):
    longest = current = 0
    for index in range(10):
        current = 0 if bits & (1 << index) else current + 1
        longest = max(longest, current)
    return longest


def _two_shape_registry():
    base = registry()
    return replace(base, shape_members={**base.shape_members, 4: "A"})


def test_complementary_shape_pairs_union_without_internal_release():
    early = _exact(bits=0b0000011111, impulse=0.02, first=0.01)
    late = _exact(shapes=(1, 4), bits=0b1111100000, impulse=0.03,
                  first=0.02, normal=(0.0, 0.0, -1.0))
    result = derive((capture(0, early, late),), reg=_two_shape_registry())
    assert len(result.strikes) == 1
    assert result.strikes[0].contact.impulse_ns == pytest.approx(0.01)
    occupied = [row for row in result.friction_sources if row.occupied]
    assert len(occupied) == 1
    assert occupied[0].end_s - occupied[0].start_s == pytest.approx(DT)
    assert not any(not row.occupied for row in result.friction_sources)


def test_strike_uses_earliest_representative_geometry_and_impulse():
    early = _exact(bits=0b0000001111, impulse=0.2, first=0.1,
                   midpoint=(0.0, 0.0, 0.0), speed=9.0)
    late = _exact(shapes=(1, 4), bits=0b1111100000, impulse=0.3,
                  first=0.2, midpoint=(1.0, 2.0, 3.0), speed=1.0,
                  normal=(0.0, 0.0, -1.0))
    result = derive((capture(0, early, late),), reg=_two_shape_registry(),
                    settings=policy(capture_radius_m=4.0))
    strike = result.strikes[0]
    assert strike.time_s == pytest.approx(0.0)
    assert strike.position_m == pytest.approx((0.0, 0.0, 0.0))
    assert strike.contact.impulse_ns == pytest.approx(0.1)
    assert strike.v_impact_m_s == pytest.approx(1.0)
    assert strike.energy_j == pytest.approx(0.05)
    assert strike.contact.duration_s == pytest.approx(0.004)


def test_same_earliest_substep_geometry_conflict_is_rejected():
    first = _exact(midpoint=(0.0, 0.0, 0.0))
    second = _exact(shapes=(1, 4), midpoint=(1.0, 0.0, 0.0),
                    normal=(0.0, 0.0, -1.0))
    with pytest.raises(ValueError, match="conflicting geometry"):
        derive((capture(0, first, second),), reg=_two_shape_registry(),
               settings=policy(capture_radius_m=2.0))


def test_same_earliest_substep_sums_first_contact_impulse():
    first = _exact(first=0.01)
    second = _exact(shapes=(1, 4), first=0.02, normal=(0.0, 0.0, -1.0))
    result = derive((capture(0, first, second),), reg=_two_shape_registry())
    assert result.strikes[0].contact.impulse_ns == pytest.approx(0.03)


def test_legacy_mask_gap_is_conservative_and_diagnosed():
    legacy = summary(first=0, last=9, occupied=5, absent=5)
    result = derive((capture(0, legacy), capture(1, legacy)),
                    settings=policy(macro_separation_s=0.002))
    assert len(result.strikes) == 1
    assert result.diagnostics["compatibility_markers"] == [
        "first_contact_impulse_missing", "occupancy_mask_missing"]
    assert len(result.sustained_pairs) == 1


def test_summary_mapping_rejects_multiple_unique_port_candidates():
    scene = sticky_scene()
    with pytest.raises(ValueError, match="support-port pairs"):
        map_summary_batch(capture(0, summary(midpoint=(0.5, 0.0, 0.0))),
                          scene, registry(), policy(capture_radius_m=0.6))


def test_same_member_pair_rejects_multiple_port_pairs_in_one_capture():
    first = _exact(midpoint=(0.0, 0.0, 0.0))
    second = _exact(shapes=(1, 4), midpoint=(1.0, 0.0, 0.0),
                    normal=(0.0, 0.0, -1.0))
    with pytest.raises(ValueError) as error:
        map_summary_batch(capture(0, first, second), sticky_scene(),
                          _two_shape_registry(), policy())
    message = str(error.value)
    assert "member pair ('A', 'B')" in message
    assert "A.face.p" in message and "B.face.p" in message
    assert "A.face.q" in message and "B.face.q" in message


def test_summary_low_force_releases_without_absence():
    low = summary(impulse=0.005, speed=0.0)
    captures = []
    for index in range(3):
        item = batch(index, time_s=(index + 1) * DT)
        item.pair_summaries = (summary(speed=0.0) if index == 0 else low,)
        captures.append(item)
    timeline = derive_automatic_contact_timeline(
        objects(), captures, registry(), (), policy(
            establish_force_n=1.0, min_duration_s=DT,
            release_force_n=1.0, release_duration_s=DT))
    assert len(timeline.spans) == 1
    assert timeline.spans[0].end_s == pytest.approx(2 * DT)


def test_frozen_pose_drift_thresholds_are_configurable():
    scene = sticky_scene()
    first = capture(0, summary(midpoint=(0.0, 0.0, 0.0)))
    moved = capture(1, summary(midpoint=(0.01, 0.0, 0.0)))
    strict = derive((first, moved), scene=scene, settings=policy(
        capture_radius_m=0.02, graph_position_drift_m=0.001))
    loose = derive((first, moved), scene=scene, settings=policy(
        capture_radius_m=0.02, graph_position_drift_m=0.02))
    assert len({row.segment_id for row in strict.friction_sources}) == 2
    assert len({row.segment_id for row in loose.friction_sources}) == 1
