"""Same-macro strength aggregation without changing event representatives."""
from dataclasses import replace

import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.automatic_contact_impact_closing import (
    precontact_closing,
)
from sensetwin.sensors.audio.automatic_contact_impact_evidence import (
    ImpactCandidate,
)
from sensetwin.sensors.audio.automatic_contact_impact_motion import (
    MotionView, batch_motion,
)
from sensetwin.sensors.audio.automatic_contact_impact_macro import (
    aggregate_macro_evidence,
)
from tests.sensors.audio.automatic_contact_fixtures import DT, policy, registry
from tests.sensors.audio.automatic_contact_v4_fixtures import member
from tests.sensors.audio.test_automatic_contact_onset_classifier import (
    _closing_capture,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    impact_events,
)


def _strength_pair(*, later_delta=0.06, later_first=0, first_first=0):
    first = _closing_capture(
        1, impulse=0.006, rise=0.006, peak_force=8.0, closing=0.1,
        first=first_first, delta=0.06)
    later = _closing_capture(
        2, impulse=0.006, rise=0.006, peak_force=14.0, closing=0.1,
        first=later_first, delta=later_delta)
    return first, later


def test_same_macro_strength_aggregates_but_event_keeps_first_rise():
    events, value = impact_events(*_strength_pair())
    assert [event.payload["kind"] for event in events] == ["impact"]
    event = events[0].payload["event"]
    assert event.time_s == pytest.approx(0.01)
    assert event.contact.impulse_ns == pytest.approx(0.006)
    assert event.contact.peak_force_n == pytest.approx(8.0)
    assert event.energy_j == pytest.approx(0.006 ** 2 / (2 * 0.1))
    assert value.diagnostics.lookahead_used == 1


def test_single_subthreshold_run_remains_push_onset():
    first, _ = _strength_pair()
    events, value = impact_events(first)
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert value.diagnostics.impacts == 0


def test_strength_does_not_cross_macro_boundary():
    first, later = _strength_pair(later_first=2)
    events, value = impact_events(
        first, later, settings=policy(macro_separation_s=0.001))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert value.diagnostics.impacts == 0


def test_inconsistent_later_momentum_is_not_added_to_macro_evidence():
    events, _ = impact_events(*_strength_pair(later_delta=1.0))
    assert [event.payload["kind"] for event in events] == ["impact"]


def test_passive_pair_precontact_closing_survives_strength_lookahead():
    first, later = _strength_pair(first_first=1)
    members = list(first.member_motion["members"])
    members[0] = {**members[0], "start_v_m_s": (0.0, 0.0, 0.2),
                  "end_v_m_s": (0.0, 0.0, 0.17)}
    first.member_motion["members"] = tuple(members)
    for item in (first, later):
        for run in item.pair_impact_runs:
            run.first_positive_closing_speed_m_s = 0.0
            run.first_positive_relative_normal_speed_m_s = 0.0
    events, _ = impact_events(first, later)
    assert [event.payload["kind"] for event in events] == ["impact"]
    assert events[0].payload["event"].v_impact_m_s == pytest.approx(0.2)


def test_actuated_pair_does_not_gain_precontact_closing():
    first, _ = _strength_pair()
    scene = tuple(replace(member(name), actuated=True) for name in ("A", "B"))
    mapping = map_summary_batch(first, scene, registry(), policy())
    row = mapping.rows[0]
    motion = MotionView(
        batch_motion(first), frozenset(), first.time_s, actuated={"A", "B"})
    candidate = row.impact_candidates[0]
    assert precontact_closing(candidate, row, motion, DT, policy()) is candidate


def test_zero_closing_candidate_keeps_empty_closing_source():
    candidate = ImpactCandidate(
        0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0), 0.001, None, (0, 1), "a", "b", 0.001,
        0.001, 0.001, 1.0, macro_release_s=0.04)
    result = aggregate_macro_evidence((candidate,))
    assert result[0].closing_speed_m_s == 0.0
    assert result[0].closing_speed_source == ""
