"""Event-local impulse, measured peak and real-artifact impact regressions."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from sensetwin.sensors.audio.automatic_contact_apply import resolve_registry
from sensetwin.sensors.audio.automatic_contact_impact_motion import (
    MotionView, event_motion_window, momentum_matches,
)
from sensetwin.sensors.audio.automatic_contact_io import open_automatic_contacts
from sensetwin.sensors.audio.automatic_contact_impact_stream import (
    DIAGNOSTIC_CAPACITY, MotionImpactDetector,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    Sink, impact_events, moving,
)


def _rise_candidate(item):
    run = item.pair_impact_runs[0]
    values = vars(run)
    item.pair_impact_runs = (SimpleNamespace(**{
        **values, "first_positive_normal_impulse_ns": 0.001,
        "peak_substep_normal_impulse_ns": 0.03,
        "rise_normal_impulse_ns": 0.02, "peak_substep_index": 3,
        "peak_normal_force_n": 12.0}),)
    return item


def test_censored_tangential_post_peak_accepts_rise_momentum():
    item = _rise_candidate(moving(delta=0.2))
    run = item.pair_impact_runs[0]
    run.first_positive_closing_speed_m_s = 0.0
    run.first_positive_relative_normal_speed_m_s = 0.0
    run.post_peak_relative_velocity_m_s = (1.0, 0.0, 0.0)
    events, _ = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["impact"]


def test_measured_peak_and_fallback_speed_are_preserved():
    item = _rise_candidate(moving(delta=0.2))
    run = item.pair_impact_runs[0]
    run.first_positive_closing_speed_m_s = 0.0
    run.first_positive_relative_normal_speed_m_s = 0.0
    events, _ = impact_events(item)
    event = events[0].payload["event"]
    assert event.contact.peak_force_n == pytest.approx(12.0)
    assert event.v_impact_m_s == pytest.approx(0.2)
    assert event.v_impact_source == "rise_impulse_reduced_mass"
    assert replace(event, time_s=2.0).v_impact_source == (
        "rise_impulse_reduced_mass")


def test_measured_relative_speed_takes_priority_over_fallback():
    item = moving(delta=0.2)
    item.pair_impact_runs[0].first_positive_closing_speed_m_s = 0.35
    item.pair_impact_runs[0].first_positive_relative_normal_speed_m_s = 0.0
    events, _ = impact_events(item)
    event = events[0].payload["event"]
    assert event.v_impact_m_s == pytest.approx(0.35)
    assert event.v_impact_source == "measured_relative_speed"


def test_stationary_candidate_keeps_push_onset_semantics():
    events, value = impact_events(moving(delta=0.0))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert value.diagnostics.rejection_counts["motion"] == 1


def test_confirmed_impact_latches_later_same_macro_candidate():
    events, value = impact_events(moving(1), moving(2))
    assert [event.payload["kind"] for event in events] == ["impact"]
    assert value.diagnostics.rejection_counts["latched"] == 1


def test_actuated_hand_uses_passive_object_momentum_tolerance():
    from tests.sensors.audio.automatic_contact_v4_fixtures import member

    hand = replace(member("A"), actuated=True)
    item = moving(delta=0.1)
    members = list(item.member_motion["members"])
    members[0]["end_v_m_s"] = (2.0, 0.0, -2.0)
    members[0]["max_delta_v_m_s"] = 2.0
    item.member_motion["members"] = tuple(members)
    events, _ = impact_events(item, scene=(hand, member("B")))
    assert [event.payload["kind"] for event in events] == ["impact"]


def test_actuated_hand_still_requires_passive_linear_momentum():
    from tests.sensors.audio.automatic_contact_v4_fixtures import member

    hand = replace(member("A"), actuated=True)
    item = moving(delta=0.0, omega=0.02)
    events, _ = impact_events(item, scene=(hand, member("B")))
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_momentum_window_includes_boundaries_and_rejects_stale_motion():
    view = MotionView(SimpleNamespace(members=()), frozenset(), 1.0)
    candidate = _window_candidate(first=0.97)
    assert event_motion_window(candidate, view, 0.03)
    assert event_motion_window(_window_candidate(first=1.0), view, 0.03)
    assert not event_motion_window(_window_candidate(first=0.96), view, 0.03)
    assert not event_motion_window(_window_candidate(duration=0.04),
                                   view, 0.03)
    stale = MotionView(SimpleNamespace(members=()), frozenset(), 1.1)
    assert not momentum_matches(candidate, None, stale, 0.03)


def _window_candidate(*, first=0.97, duration=0.03):
    return SimpleNamespace(first_contact_s=first, rise_duration_s=duration)


def test_rejection_counts_and_recent_ring_stay_bounded():
    item = moving(delta=2.0)
    events, value = impact_events(*(item for _ in range(100)))
    assert all(event.payload["kind"] != "impact" for event in events)
    assert value.diagnostics.rejection_counts["momentum_residual"] == 1
    assert value.diagnostics.rejection_counts["latched"] == 99
    assert len(value.diagnostics.recent) == DIAGNOSTIC_CAPACITY


def test_real_metal_wood_artifact_uses_primary_impact(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    folder = root / ("outputs/sonic_collide_uniform_pbr_upright_v2/audio")
    if not (folder / "automatic_contacts.npz").exists():
        pytest.skip("real Sonic Collide artifact is not available")
    contacts = open_automatic_contacts(folder / "automatic_contacts.npz")
    with open_observation_artifact(folder / "audio_observation.npz") as obs:
        objects = obs.scene.group_objects
    batches = contacts.iter_batches()
    first = next(batches)
    registry = resolve_registry(contacts.cfg, (first,))
    sink = Sink()
    detector = MotionImpactDetector(
        objects, registry, contacts.manifest["policy"], sink)
    candidates = []
    original = detector._candidate

    def observe(state, row, candidate, motion, batch):
        if row.source_id == "automatic:specimen:support":
            candidates.append(candidate.first_contact_s)
        return original(state, row, candidate, motion, batch)

    monkeypatch.setattr(detector, "_candidate", observe)
    detector.process(first)
    for batch in batches:
        detector.process(batch)
    events = [record.payload["event"] for record in sink.events
              if record.payload["kind"] == "impact"
              and record.payload["source_id"] == "automatic:specimen:support"]
    assert len(events) == 1
    event = events[0]
    assert event.time_s == pytest.approx(15.1115)
    assert event.contact.peak_force_n == pytest.approx(1.5543078184)
    assert event.energy_j == pytest.approx(29.117968805e-6, rel=1e-6)
    assert any(time == pytest.approx(15.1466666667) for time in candidates)
    later = (record for record in sink.events if record.time_s >= 15.1467)
    assert not any(record.payload["kind"] == "impact"
                   and record.payload["source_id"] == (
                       "automatic:specimen:support") for record in later)
