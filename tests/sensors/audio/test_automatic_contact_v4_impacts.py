"""Version-4 impact-run joins, representative gating and episode latches."""
from dataclasses import fields, replace
from types import SimpleNamespace
from typing import get_type_hints

import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.automatic_contact_impact_evidence import (
    ImpactCandidate, ImpactContribution, impact_candidates,
)
from sensetwin.sensors.audio.automatic_contact_summary_evidence import (
    Occupancy, summary_sample,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, policy, registry,
)
from tests.sensors.audio.automatic_contact_v4_fixtures import (
    capture, derive, extra_registry, measured, member, one, run,
)


def test_run_join_uses_run_geometry_not_summary_first_geometry():
    summary = measured(0b1111, midpoint=(1.0, 2.0, 3.0))
    witness = run(summary, first=2, peak_index=3,
                  midpoint=(4.0, 5.0, 6.0))
    mapped = map_summary_batch(
        one(summary, witness), (member("A"), member("B")),
        registry(), policy(capture_radius_m=100)).rows[0]
    assert mapped.first_contact_s == pytest.approx(0.005)
    assert mapped.position_world_m == pytest.approx((4.0, 5.0, 6.0))
    assert mapped.impact_candidates[0].duration_s == pytest.approx(0.005)


@pytest.mark.parametrize("change,match", (
    ({"sample_index": 9}, "matching summary"),
    ({"first_positive_substep": 4}, "first-positive"),
    ({"first_positive_normal_impulse_ns": 0.0}, "positive"),
    ({"first_positive_normal_impulse_ns": float("nan")}, "finite"),
    ({"peak_substep_index": 1}, "peak substep"),
    ({"peak_substep_normal_impulse_ns": 0.001,
      "peak_substep_index": 3}, "peak is below"),
    ({"rise_normal_impulse_ns": 0.001}, "rise is below"),
    ({"rise_normal_impulse_ns": float("nan")}, "finite"),
    ({"peak_normal_force_n": 0.0}, "positive"),
    ({"peak_normal_force_n": 12.9}, "peak normal force"),
    ({"normal_a_to_b": (0.0, 0.0, 2.0)}, "unit length"),
))
def test_invalid_run_rows_are_rejected(change, match):
    summary = measured(0b1111)
    witness = SimpleNamespace(**{**vars(run(summary, first=2)), **change})
    item = one(summary, witness)
    item.pair_impact_runs = (witness,)
    with pytest.raises(ValueError, match=match):
        map_summary_batch(item, (member("A"), member("B")),
                          registry(), policy())


def test_missing_and_duplicate_summary_joins_are_rejected():
    summary = measured(0b1111)
    witness = run(summary)
    item = one(summary, witness)
    item.pair_summaries = ()
    with pytest.raises(ValueError, match="exactly one matching summary"):
        map_summary_batch(
            item, (member("A"), member("B")), registry(), policy())
    item.pair_summaries = (summary, summary)
    with pytest.raises(ValueError, match="exactly one matching summary"):
        map_summary_batch(
            item, (member("A"), member("B")), registry(), policy())


def test_complementary_shape_pairs_union_before_contiguous_duration():
    first = measured(0b100111)
    second = measured(0b111000, shapes=(1, 4))
    item = capture(0, (first, (run(first),)),
                   (second, (run(second),)))
    mapped = map_summary_batch(item, (member("A"), member("B")),
                               extra_registry(), policy()).rows[0]
    assert mapped.impact_candidates[0].duration_s == pytest.approx(0.01 / 6)
    result = derive((item,), reg=extra_registry())
    occupied = [row for row in result.friction_sources if row.occupied]
    assert len(occupied) == 1
    assert occupied[0].end_s - occupied[0].start_s == pytest.approx(0.01)


def test_same_substep_impulses_sum_before_gating_with_lexicographic_tie():
    first = measured(0b1111, impulse=0.006, speed=0.0)
    second = measured(0b1111, impulse=0.006, shapes=(1, 4), speed=1.0,
                      normal=(0.0, 0.0, -1.0))
    item = capture(0, (first, (run(first),)), (second, (run(second),)))
    result = derive((item,), reg=extra_registry(),
                    settings=policy(impact_normal_impulse_ns=0.01))
    assert len(result.strikes) == 1
    assert result.strikes[0].contact.impulse_ns == pytest.approx(0.012)
    mapped = map_summary_batch(item, (member("A"), member("B")),
                               extra_registry(), policy()).rows[0]
    assert mapped.impact_candidates[0].shape_pair == (0, 1)
    assert mapped.impact_candidates[0].closing_speed_m_s == 0.0
    assert (mapped.impact_candidates[0].port_a,
            mapped.impact_candidates[0].port_b) == ("A.face.p", "B.face.p")
    assert (result.strikes[0].contact.port_a,
            result.strikes[0].contact.port_b) == ("A.face.p", "B.face.p")


def test_largest_same_substep_contributor_supplies_closing_speed():
    first = measured(0b1111, impulse=0.012, speed=0.001)
    second = measured(0b1111, impulse=0.008, shapes=(1, 4), speed=0.002,
                      normal=(0.0, 0.0, -1.0))
    item = capture(0, (first, (run(first, rise=0.014),)),
                   (second, (run(second, rise=0.02),)))
    mapped = map_summary_batch(item, (member("A"), member("B")),
                               extra_registry(), policy()).rows[0]
    candidate = mapped.impact_candidates[0]
    assert candidate.shape_pair == (1, 4)
    assert candidate.closing_speed_m_s == pytest.approx(0.002)


def test_same_substep_aggregation_sums_rise_and_uses_longest_duration():
    first = measured(0b1111, impulse=0.001, speed=0.001,
                     midpoint=(1.0, 0.0, 0.0))
    second = measured(0b1111, impulse=0.002, shapes=(1, 4), speed=0.002,
                      normal=(0.0, 0.0, -1.0), midpoint=(1.0, 0.0, 0.0))
    item = capture(0, (first, (run(first, peak_index=1, rise=0.004),)),
                   (second, (run(second, peak_index=3, rise=0.006),)))
    mapped = map_summary_batch(item, (member("A"), member("B")),
                               extra_registry(), policy(capture_radius_m=1.0)
                               ).rows[0]
    candidate = mapped.impact_candidates[0]
    assert candidate.rise_impulse_ns == pytest.approx(0.01)
    assert candidate.rise_duration_s == pytest.approx(0.01)
    assert candidate.first_impulse_ns == pytest.approx(0.003)
    assert candidate.closing_speed_m_s == pytest.approx(0.002)
    assert candidate.midpoint_world_m == pytest.approx((1.0, 0.0, 0.0))


def test_later_onset_can_qualify_by_measured_rise_impulse():
    summary = measured(0x7fff, impulse=0.0012757, speed=0.0)
    witness = run(summary, first=1, peak=0.002045, peak_index=14,
                  rise=0.0135, duration=0.015)
    result = derive((one(summary, witness, duration=0.015),),
                    settings=policy(impact_normal_impulse_ns=0.01))
    assert len(result.strikes) == 1
    assert result.strikes[0].time_s == pytest.approx(0.001)
    assert result.strikes[0].contact.impulse_ns == pytest.approx(0.0135)
    assert result.strikes[0].contact.duration_s == pytest.approx(0.014)


def test_conflicting_same_substep_geometry_is_rejected():
    first = measured(0b1111)
    second = measured(0b1111, shapes=(1, 4), midpoint=(1.0, 0.0, 0.0),
                      normal=(0.0, 0.0, -1.0))
    item = capture(0, (first, (run(first),)), (second, (run(second),)))
    with pytest.raises(ValueError, match="conflicting geometry"):
        map_summary_batch(item, (member("A"), member("B")),
                          extra_registry(), policy(capture_radius_m=1.0))


def test_peak_qualifies_but_rise_supplies_event_measurements():
    summary = measured(0b1111, impulse=0.002, speed=0.0,
                       midpoint=(1.0, 2.0, 3.0))
    witness = run(summary, first=2, peak=0.0325, peak_index=3, rise=0.003,
                  peak_force=0.0325 / (DT / summary.substep_count))
    result = derive((one(summary, witness),),
                    settings=policy(capture_radius_m=100))
    strike = result.strikes[0]
    assert strike.time_s == pytest.approx(0.005)
    assert strike.contact.impulse_ns == pytest.approx(0.003)
    assert strike.contact.duration_s == pytest.approx(0.005)
    assert strike.position_m == pytest.approx((1.0, 2.0, 3.0))
    assert strike.energy_j == pytest.approx(0.003 ** 2 / (2 * 0.1))


def test_impact_records_require_peak_measurements():
    for record, names in (
            (ImpactContribution, ("peak_impulse_ns", "peak_substep_index",
                                  "rise_impulse_ns", "rise_duration_s",
                                  "peak_force_n")),
            (ImpactCandidate, ("peak_impulse_ns", "rise_impulse_ns",
                               "rise_duration_s", "peak_force_n"))):
        values = {field.name: None for field in fields(record)}
        for name in names:
            incomplete = dict(values)
            incomplete.pop(name)
            with pytest.raises(TypeError, match=name):
                record(**incomplete)
    hints = get_type_hints(ImpactContribution)
    assert hints["peak_impulse_ns"] is float
    assert hints["peak_substep_index"] is int
    assert hints["rise_impulse_ns"] is float
    assert hints["rise_duration_s"] is float
    assert hints["peak_force_n"] is float


def test_candidate_peak_cannot_drop_missing_contributor_measurements():
    summary = measured(0b1)
    witness = run(summary)
    missing = ImpactContribution(
        (summary.shape0, summary.shape1), witness.first_positive_substep,
        "A.face.p", "B.face.p",
        witness.first_positive_normal_impulse_ns,
        witness.first_positive_closing_speed_m_s, witness.midpoint_world_m,
        witness.normal_a_to_b, witness.normal_a_to_b, None,
        witness.peak_substep_index, witness.rise_normal_impulse_ns, 0.001,
        witness.peak_normal_force_n)
    occupancy = Occupancy(1, 1, 0.001, 0, 0, 0.001, 0.0, 0.0)
    present = replace(
        missing, peak_impulse_ns=witness.peak_substep_normal_impulse_ns,
        rise_impulse_ns=witness.rise_normal_impulse_ns, rise_duration_s=0.001,
        peak_force_n=witness.peak_normal_force_n)
    with pytest.raises(TypeError):
        impact_candidates(occupancy, (missing, present), 0.0, 0.02)


def test_rise_measurements_have_no_occupancy_duration_fallback():
    occupancy = SimpleNamespace(mask=None, substep_count=4, substep_dt=0.001)
    with pytest.raises(TypeError):
        impact_candidates(occupancy, (), 0.0, 0.02)


def test_summary_and_mapping_never_carry_total_impulse_as_strike_impulse():
    summary = measured(0b1111, impulse=0.2)
    batch = one(summary, run(summary, impulse=0.02))
    sample = summary_sample(summary, batch)
    assert sample.normal_impulse_ns == pytest.approx(0.2)
    assert not hasattr(sample, "impact_impulse_ns")
    mapped = map_summary_batch(
        batch, (member("A"), member("B")), registry(), policy()).rows[0]
    assert not hasattr(mapped, "impact_impulse_ns")
    assert mapped.impact_candidates[0].impulse_ns == pytest.approx(0.02)
    assert mapped.impact_candidates[0].rise_impulse_ns == pytest.approx(0.02)


def test_static_static_pair_never_qualifies():
    summary = measured(0b1111)
    scene = (replace(member("A"), is_static=True),
             replace(member("B"), is_static=True))
    result = derive((one(summary, run(summary, peak=0.03, peak_index=3)),),
                    scene=scene)
    assert not result.strikes


def test_macro_gap_splits_runs_and_resets_impact_latch():
    summary = measured(0b1110111, impulse=0.02, speed=1.0)
    item = one(summary, run(summary, first=0),
               run(summary, first=4), duration=0.01)
    result = derive((item,), settings=policy(macro_separation_s=0.001))
    assert [strike.time_s for strike in result.strikes] == pytest.approx(
        [0.0, 4 * 0.01 / 7])


def test_later_onset_in_same_macro_cannot_replace_earliest_representative():
    early = measured(0b1000011111, impulse=0.001, speed=0.0)
    late = measured(0b1111100000, shapes=(1, 4), impulse=0.02, speed=1.0)
    item = capture(0, (early, (run(early),)), (late, (run(late),)))
    result = derive((item,), reg=extra_registry())
    assert not result.strikes


def test_later_macro_can_qualify_after_subthreshold_earliest_macro():
    early = measured(0b1000000011, impulse=0.001, speed=0.0)
    late = measured(0b1001100000, shapes=(1, 4), impulse=0.02, speed=1.0)
    item = capture(0, (early, (run(early),)), (late, (run(late),)),
                   duration=0.01)
    result = derive((item,), reg=extra_registry(),
                    settings=policy(macro_separation_s=0.003))
    assert [strike.time_s for strike in result.strikes] == pytest.approx(
        [0.005])


def test_subthreshold_candidate_does_not_lock_later_qualification():
    low = measured(0b1111, impulse=0.001, speed=0.0)
    high = measured(0b1111, impulse=0.02, speed=0.0)
    result = derive((capture(0, (low, (run(low),))),
                     capture(1, (high, (run(high),)))))
    assert len(result.strikes) == 1
    assert result.strikes[0].time_s == pytest.approx(DT)


def test_micro_dropout_and_later_peak_do_not_restrike():
    first = measured(0b11, impulse=0.02, speed=1.0)
    later = measured(0b11, impulse=0.02, speed=1.0)
    witness = run(later, peak=0.03, peak_index=1)
    result = derive((capture(0, (first, (run(first),))), capture(1),
                     capture(2, (later, (witness,)))))
    assert len(result.strikes) == 1


def test_v4_prefix_truncation_preserves_prior_strikes_and_rows():
    summary = measured(0b1111)
    captures = tuple(capture(index, (summary, (run(summary),)))
                     for index in range(3))
    full = derive(captures)
    prefix = derive(captures[:2])
    assert prefix.strikes == full.strikes[:len(prefix.strikes)]
    assert prefix.friction_sources == full.friction_sources[:len(
        prefix.friction_sources)]
