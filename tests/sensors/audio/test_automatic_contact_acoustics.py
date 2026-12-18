"""Independent summary-aware acoustic lifecycle and event merge tests."""
from __future__ import annotations
from dataclasses import replace
import pytest
from sensetwin.sensors.audio.automatic_contact_acoustics import (
    AutomaticContactSustainedPair, continuous_friction_sources,
    derive_independent_automatic_contact_acoustics,
    merge_automatic_contact_events,
)
from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.automatic_contact_apply_window import (
    apply_automatic_contact_window,
)
from sensetwin.sensors.audio.automatic_contact_model import (
    FrameTransform, PairAcousticSummary, PairImpactRun,
)
from sensetwin.sensors.audio.newton_contact import GroupFrame
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, objects, pose, policy, registry, sticky_scene,
)
from tests.sensors.audio.test_automatic_contact_apply import (
    artifact, event, member, observation,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    motion_record,
)
from tests.sensors.audio.automatic_contact_v4_fixtures import legacy_motion
def summary(*, impulse=0.02, speed=1.0, work=0.01, slip=0.01,
            shapes=(0, 1), first=0, last=9, absent=0, tangent=(0.01, 0, 0),
            normal=(0.0, 0.0, 1.0), occupied=None, substeps=10,
            midpoint=(0.0, 0.0, 0.0)):
    occupied = last - first + 1 if occupied is None else occupied
    mask = ((1 << occupied) - 1) << first
    duration = DT * occupied / substeps
    return PairAcousticSummary(
        0, *shapes, substeps, occupied, first, last, absent, impulse,
        tangent, work, slip, speed, midpoint, normal,
        occupancy_packed_bits=mask,
        rolling_work_j=0.0, spin_work_j=0.0,
        slip_speed_m_s=slip / duration if duration else 0.0,
        rolling_speed_rad_s=0.0, spin_speed_rad_s=0.0)
def capture(index, *summaries):
    item = batch(index, time_s=(index + 1) * DT)
    item.pair_summaries = tuple(summaries)
    item.pair_impact_runs = tuple(
        PairImpactRun(
            item.sample_index, row.world, row.shape0, row.shape1,
            row.first_occupied_substep, row.normal_impulse_ns,
            row.first_closing_speed_m_s, row.first_midpoint_world_m,
            row.first_normal_a_to_b, row.normal_impulse_ns,
            row.first_occupied_substep, row.normal_impulse_ns,
            row.normal_impulse_ns / (DT / row.substep_count),
            post_peak_relative_velocity_m_s=row.first_normal_a_to_b,
            post_peak_relative_angular_velocity_rad_s=(0.0, 0.0, 0.0),
            substep_time_s=0.0, first_positive_relative_normal_speed_m_s=1.0)
        for row in summaries if row.normal_impulse_ns > 0.0)
    item.member_motion = legacy_motion(summaries)
    return item
def derive(captures, *, settings=None, reg=None, scene=None):
    return derive_independent_automatic_contact_acoustics(
        scene or (member("A"), member("B")), captures, reg or registry(),
        settings or policy(), motion_initialized=True, return_strikes=True)
def test_zero_force_candidate_then_first_low_speed_impulse_strikes_once():
    resting = summary(impulse=0.0, speed=0.0, work=0.0, slip=0.0,
                      tangent=(0.0, 0.0, 0.0))
    result = derive((capture(0, resting),
                     capture(1, summary(impulse=0.0148, speed=0.004)),
                     capture(2, summary(impulse=0.02, speed=1.0))))
    assert len(result.strikes) == 1
    assert result.strikes[0].time_s == pytest.approx(DT)
    assert result.strikes[0].contact.impulse_ns == pytest.approx(0.0148)
def test_zero_closing_static_dynamic_contact_is_push_not_impact():
    resting = summary(impulse=0.02, speed=0.0)
    result = derive(tuple(capture(index, resting) for index in range(4)))
    assert not result.strikes
    assert result.diagnostics["push_onsets"] == 1
def test_subthreshold_candidate_load_consumes_later_impact_onset():
    low = summary(impulse=0.001, speed=0.0)
    result = derive((capture(0, low),
                     capture(1, summary(impulse=0.02, speed=0.004))))
    assert not result.strikes
    assert result.diagnostics["push_onsets"] == 1
    assert result.diagnostics["rejection_counts"]["contact_strength"] == 1
    assert result.diagnostics["rejection_counts"]["latched"] == 1
def test_summary_impulses_are_newton_seconds_not_milliseconds():
    result = derive((capture(0, summary()),))
    assert result.strikes[0].energy_j == pytest.approx(0.002)
    row = result.friction_sources[0]
    assert row.normal_load_n == pytest.approx(2.0)
    assert row.tangential_force_world_n == pytest.approx((-1.0, 0.0, 0.0))


def test_derivation_maps_each_capture_once(monkeypatch):
    from sensetwin.sensors.audio import (
        automatic_contact_acoustics as acoustics,
    )
    from sensetwin.sensors.audio import (
        automatic_contact_impact_stream as stream)

    calls = []
    original = acoustics.map_summary_batch

    def counted(*args, **kwargs):
        calls.append(args[0].sample_index)
        return original(*args, **kwargs)

    monkeypatch.setattr(acoustics, "map_summary_batch", counted)
    monkeypatch.setattr(stream, "map_summary_batch", counted)
    result = derive((capture(0, summary()), capture(1, summary()),
                     capture(2, summary())))
    assert calls == [0, 1, 2]
    assert len(result.strikes) == 1


def test_force_jitter_inside_sustained_pair_does_not_restrike():
    result = derive((capture(0, summary()),
                     capture(1, summary(impulse=0.002, speed=0.0))))
    assert len(result.strikes) == 1
    assert result.strikes[0].contact.impulse_ns == pytest.approx(0.02)
@pytest.mark.parametrize("changes,thresholds", (
    ({"speed": 1.0, "impulse": 0.002},
     {"impact_normal_impulse_ns": 0.001, "impact_peak_force_n": 1.0}),
    ({"speed": 0.004, "impulse": 0.02},
     {"impact_closing_speed_m_s": 0.004}),
))
def test_true_macro_reimpact_uses_closing_speed_or_impulse_policy(
        changes, thresholds):
    result = derive((capture(0, summary()), capture(1), capture(2),
                     capture(3, summary(**changes))),
                    settings=policy(**thresholds))
    assert [item.time_s for item in result.strikes] == pytest.approx(
        [0.0, 3 * DT])
    assert len(result.sustained_pairs) == 2


def test_legacy_acoustics_preserves_explicit_mapping_policy():
    from types import SimpleNamespace

    extra = SimpleNamespace(id="q", kind="point", position=(0.002, 0, 0),
                            normal=(0, 0, -1), radius_m=0.01)
    item = capture(0, summary(midpoint=(0.0015, 0, 0)))
    scene = []
    for obj in objects((extra,)):
        elements = tuple(SimpleNamespace(**vars(element), material="hardwood")
                         for element in obj.spec.elements)
        spec = SimpleNamespace(**{**vars(obj.spec), "elements": elements})
        scene.append(SimpleNamespace(
            **{**vars(obj), "mass_kg": 0.2, "is_static": False, "spec": spec}))
    result = derive((item,), scene=tuple(scene), settings=policy(
        capture_radius_m=0.02, graph_normal_drift_deg=55.0))
    assert len(result.friction_sources) == 1


def test_micro_dropout_stays_sustained_with_zero_power_and_no_restrike():
    result = derive((capture(0, summary()), capture(1),
                     capture(2, summary(impulse=0.002, speed=0.0))))
    assert len(result.strikes) == 1
    assert len(result.sustained_pairs) == 1
    zero = next(row for row in result.friction_sources if not row.occupied)
    assert zero.start_s == pytest.approx(DT)
    assert zero.end_s == pytest.approx(2 * DT)
    assert zero.power_w == 0.0
def test_partial_micro_gap_uses_longest_absence_without_restrike():
    partial = summary(last=8, occupied=9, absent=1)
    result = derive((capture(0, partial),
                     capture(1, summary(impulse=0.002, speed=0.0))))
    assert len(result.strikes) == 1
    assert len(result.sustained_pairs) == 1
def test_partial_longest_absence_can_release_before_next_contact():
    partial = summary(last=7, occupied=8, absent=2)
    result = derive((capture(0, partial), capture(1, summary())),
                    settings=policy(macro_separation_s=0.002))
    assert [item.time_s for item in result.strikes] == pytest.approx([0.0, DT])
def test_candidate_period_friction_is_retained_before_any_impact():
    result = derive((capture(0, summary(impulse=0.001, speed=0.0,
                                        work=0.02, slip=0.02)), capture(1)))
    assert not result.strikes
    assert result.friction_sources[0].power_w == pytest.approx(2.0)
    assert result.friction_sources[0].slip_speed_m_s == pytest.approx(2.0)
    assert result.friction_sources[-1].power_w == 0.0
def test_stop_is_zero_at_causal_macro_release_without_later_rows():
    captures = (capture(0, summary()), capture(1), capture(2), capture(3))
    result = derive(captures)
    last = result.friction_sources[-1]
    assert last.power_w == 0.0
    assert last.end_s == pytest.approx(3 * DT)
    assert all(row.end_s <= 3 * DT + 1e-12 for row in result.friction_sources)
    source = continuous_friction_sources(result.friction_sources)[0]
    assert source.end_s == pytest.approx(3 * DT)
    assert source.power_w[-1] == 0.0
def test_multiple_shape_pairs_aggregate_by_canonical_port_pair():
    base = registry()
    reg = replace(base, shape_members={**base.shape_members, 4: "A"})
    item = capture(0, summary(), summary(shapes=(1, 4), impulse=0.03,
                                        normal=(0.0, 0.0, -1.0)))
    item.member_motion = motion_record(0.25)
    result = derive((item,), reg=reg)
    assert len(result.strikes) == 1
    assert result.strikes[0].contact.impulse_ns == pytest.approx(0.05)
    occupied = [row for row in result.friction_sources if row.occupied]
    assert len(occupied) == 1
    assert occupied[0].power_w == pytest.approx(2.0)
def test_summary_only_contact_maps_and_applies_without_manifold_rows(tmp_path):
    captures = (capture(0), capture(1, summary()), capture(2, summary()))
    assert all(not item.contacts for item in captures)
    result, diagnostics = apply_automatic_contact_window(
        observation((member("A"), member("B")), [event(DT)]),
        artifact(tmp_path, captures))
    assert len(result.events) == 1
    assert result.events[0].contact.source == "automatic"
    assert result.events[0].measured_load is not None
    assert len(result.friction_sources) == 1
    assert diagnostics["replaced_events"] == [event(DT)]
def test_event_dedup_prefers_measured_and_preserves_unrelated(tmp_path):
    unrelated = DiscreteStrikeEvent(3 * DT, 1.0)
    result, diagnostics = apply_automatic_contact_window(
        observation((member("A"), member("B")),
        [event(DT), event(2 * DT), unrelated]),
        artifact(tmp_path, (capture(0, summary()), capture(1, summary()),
                            capture(2, summary()))))
    assert result.events == (event(DT), event(2 * DT), unrelated)
    assert diagnostics["push_onsets"] == 1
    assert not diagnostics["replaced_events"]
    assert not diagnostics["suppressed_events"]
def test_ambiguous_sustained_attribution_preserves_event_with_diagnostic():
    pair = AutomaticContactSustainedPair("a", "A.face.p", "B.face.p", 0.0, 1.0)
    other = replace(pair, source_id="b")
    measured = event(0.5)
    diagnostics = {}
    merged = merge_automatic_contact_events(
        (measured,), (), (pair, other), diagnostics)
    assert merged == (measured,)
    assert diagnostics["ambiguous_events"] == [measured]
def test_candidate_micro_dropout_does_not_create_false_reimpact():
    low = summary(impulse=0.001, speed=0.0)
    result = derive((capture(0, low), capture(1), capture(2, low)))
    assert not result.strikes
    assert len(result.friction_sources) == 3
    assert result.friction_sources[1].power_w == 0.0
def test_continuous_candidate_force_accumulation_never_strikes():
    result = derive((capture(0, summary(impulse=0.006, speed=0.0)),
                     capture(1, summary(impulse=0.006, speed=0.0))))
    assert not result.strikes
    assert all(row.occupied for row in result.friction_sources)
def four_members():
    base = registry()
    transforms = {**base.body_to_member, "C": FrameTransform(),
                  "D": FrameTransform()}
    reg = replace(
        base, shape_members={0: "A", 1: "B", 2: "C", 3: "D"},
        body_members={10: "A", 11: "B", 12: "C", 13: "D", -1: -1},
        ignored_shapes=frozenset(), body_to_member=transforms)
    return reg, tuple(member(name) for name in ("A", "B", "C", "D"))
def four_poses(item):
    item.contact_body_poses += (pose(12), pose(13))
    item.event_body_poses += (pose(12), pose(13))
    item.body_world.update({12: 0, 13: 0}); return item
