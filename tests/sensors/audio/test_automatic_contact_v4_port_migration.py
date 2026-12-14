"""Run-level port attribution across the member-pair contact lifecycle."""
from dataclasses import replace

import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.automatic_contact_model import FrameTransform
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, pose, policy, registry, sticky_scene,
)
from tests.sensors.audio.automatic_contact_v4_fixtures import (
    capture, derive, extra_registry, measured, member, run,
)


def test_same_shape_pair_runs_keep_ports_and_one_friction_representative():
    summary = measured(0b111001)
    early = run(summary, first=0, midpoint=(0.0, 0.0, 0.0))
    late = run(summary, first=3, midpoint=(1.0, 0.0, 0.0))
    item = capture(0, (summary, (early, late)))
    settings = policy(capture_radius_m=1.01, macro_separation_s=0.001)
    mapped = map_summary_batch(
        item, sticky_scene(), registry(), settings).rows
    assert [(row.port_a, row.port_b) for row in mapped] == [
        ("A.face.p", "B.face.p"), ("A.face.q", "B.face.q")]
    assert [[(candidate.first_substep, candidate.port_a, candidate.port_b)
             for candidate in row.impact_candidates] for row in mapped] == [
        [(0, "A.face.p", "B.face.p")],
        [(3, "A.face.q", "B.face.q")]]

    result = derive((item,), settings=settings, scene=sticky_scene())
    assert [strike.time_s for strike in result.strikes] == pytest.approx(
        [0.0, 3 * DT / 6])
    assert [(strike.contact.port_a, strike.contact.port_b)
            for strike in result.strikes] == [
        ("A.face.p", "B.face.p"), ("A.face.q", "B.face.q")]
    assert result.friction_sources
    assert {(row.port_a, row.port_b) for row in result.friction_sources} == {
        ("A.face.p", "B.face.p")}
    assert len({row.source_id for row in result.friction_sources}) == 1
    assert len({row.segment_id for row in result.friction_sources}) == 1


def test_cross_capture_port_migration_splits_friction_not_impact_latch():
    summary = measured(0b1111)
    first = capture(0, (summary, (run(
        summary, midpoint=(0.0, 0.0, 0.0)),)))
    second = capture(1, (summary, (run(
        summary, midpoint=(1.0, 0.0, 0.0)),)))
    result = derive(
        (first, second), settings=policy(capture_radius_m=1.01),
        scene=sticky_scene())
    assert len(result.strikes) == 1
    assert result.strikes[0].contact.port_a == "A.face.p"
    assert len({row.source_id for row in result.friction_sources}) == 1
    assert len({row.segment_id for row in result.friction_sources}) == 2
    assert {row.port_a for row in result.friction_sources} == {
        "A.face.p", "A.face.q"}


def test_summary_geometry_does_not_choose_any_run_port_or_friction_owner():
    summary = replace(
        measured(0b1111), first_midpoint_world_m=(0.5, 0.0, 0.0),
        normal_impulse_ns=0.02, tangential_impulse_ns=(0.25, -0.5, 0.75),
        friction_work_j=0.01, slip_distance_m=0.02)
    early = run(summary, first=0, midpoint=(0.0, 0.0, 0.0))
    late = run(summary, first=2, midpoint=(1.0, 0.0, 0.0))
    mapped = map_summary_batch(
        capture(0, (summary, (early, late))), sticky_scene(), registry(),
        policy(capture_radius_m=1.01)).rows
    assert [(row.port_a, row.port_b) for row in mapped] == [
        ("A.face.p", "B.face.p"), ("A.face.q", "B.face.q")]
    first, second = mapped
    assert first.normal_impulse_ns == pytest.approx(0.02)
    assert first.tangential_impulse_ns == pytest.approx((-0.25, 0.5, -0.75))
    assert first.friction_work_j == pytest.approx(0.01)
    assert first.slip_distance_m == pytest.approx(0.02)
    assert second.normal_impulse_ns == 0.0
    assert second.tangential_impulse_ns == (0.0, 0.0, 0.0)
    assert second.friction_work_j == 0.0
    assert second.slip_distance_m == 0.0
    assert [(item.first_substep, item.port_a, item.port_b)
            for row in mapped for item in row.impact_candidates] == [
        (0, "A.face.p", "B.face.p"), (2, "A.face.q", "B.face.q")]


def test_same_port_runs_merge_without_duplicating_summary_friction():
    summary = replace(measured(0b1111), normal_impulse_ns=0.02,
                      tangential_impulse_ns=(0.25, 0.0, 0.0),
                      friction_work_j=0.01, slip_distance_m=0.02)
    early = run(summary, first=0, midpoint=(0.0, 0.0, 0.0))
    late = run(summary, first=2, midpoint=(0.25, 0.0, 0.0))
    mapped = map_summary_batch(
        capture(0, (summary, (early, late))), sticky_scene(), registry(),
        policy(capture_radius_m=1.01)).rows
    assert len(mapped) == 1
    row = mapped[0]
    assert (row.port_a, row.port_b) == ("A.face.p", "B.face.p")
    assert row.normal_impulse_ns == pytest.approx(0.02)
    assert row.tangential_impulse_ns == pytest.approx((-0.25, 0.0, 0.0))
    assert row.friction_work_j == pytest.approx(0.01)
    assert row.slip_distance_m == pytest.approx(0.02)
    assert row.occupied_duration_s == pytest.approx(0.01)


def test_equal_time_friction_representative_uses_canonical_port_order():
    summary = replace(measured(0b1111), friction_work_j=0.01)
    right = run(summary, first=0, midpoint=(1.0, 0.0, 0.0))
    left = run(summary, first=0, midpoint=(0.0, 0.0, 0.0))
    mapped = map_summary_batch(
        capture(0, (summary, (right, left))), sticky_scene(), registry(),
        policy(capture_radius_m=1.01)).rows
    assert mapped[0].port_a == "A.face.p"
    assert mapped[0].friction_work_j == pytest.approx(0.01)
    assert mapped[1].port_a == "A.face.q"
    assert mapped[1].friction_work_j == 0.0


def test_friction_keeps_mapped_tangent_orientation_for_reversed_members():
    summary = replace(measured(0b1111), tangential_impulse_ns=(0.25, 0, 0))
    reg = replace(registry(), shape_members={0: "B", 1: "A"})
    mapped = map_summary_batch(
        capture(0, (summary, (run(summary),))), sticky_scene(), reg,
        policy()).rows
    assert len(mapped) == 1
    assert mapped[0].tangential_impulse_ns == pytest.approx((0.25, 0, 0))


@pytest.mark.parametrize("summary,reg,field,expected", (
    (measured(0b1, shapes=(0, 2)), registry(),
     "ignored_contacts", ((0, 2),)),
    (measured(0b1, shapes=(0, 4)), registry(), "unresolved_shapes", (4,)),
    (measured(0b1, shapes=(0, 4)), extra_registry(),
     "unsupported_contacts", ("bilateral friction unavailable: (0, 4)",)),
))
def test_summary_only_mapping_still_diagnoses_unmapped_contacts(
        summary, reg, field, expected):
    mapping = map_summary_batch(
        capture(0, (summary, ())), sticky_scene(), reg, policy())
    assert not mapping.rows
    assert getattr(mapping, field) == expected


@pytest.mark.parametrize("geometry,match", (
    ({"midpoint": (0.5, 0.0, 0.0)}, "equal summed distance"),
    ({"normal": (1.0, 0.0, 0.0)}, "0 support-port pairs"),
))
def test_ambiguous_or_unsupported_run_geometry_does_not_use_summary(
        geometry, match):
    summary = measured(0b1111)
    witness = run(summary, **geometry)
    with pytest.raises(ValueError, match=match):
        map_summary_batch(
            capture(0, (summary, (witness,))), sticky_scene(), registry(),
            policy(capture_radius_m=1.01))


def test_simultaneous_independent_member_pairs_are_not_time_deduplicated():
    reg, scene = four_members()
    first = measured(0b1111)
    second = measured(0b1111, shapes=(2, 3))
    item = capture(0, (first, (run(first),)), (second, (run(second),)))
    item.contact_body_poses += (pose(12), pose(13))
    item.event_body_poses += (pose(12), pose(13))
    item.body_world.update({12: 0, 13: 0})
    result = derive((item,), reg=reg, scene=scene)
    assert [strike.time_s for strike in result.strikes] == pytest.approx(
        [0.0, 0.0])
    assert {(strike.contact.port_a, strike.contact.port_b)
            for strike in result.strikes} == {
        ("A.face.p", "B.face.p"), ("C.face.p", "D.face.p")}


def four_members():
    base = registry()
    transforms = {**base.body_to_member, "C": FrameTransform(),
                  "D": FrameTransform()}
    reg = replace(
        base, shape_members={0: "A", 1: "B", 2: "C", 3: "D"},
        body_members={10: "A", 11: "B", 12: "C", 13: "D", -1: -1},
        ignored_shapes=frozenset(), body_to_member=transforms)
    return reg, tuple(member(name) for name in ("A", "B", "C", "D"))
