"""Event-local impulse, measured peak and real-artifact impact regressions."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from sensetwin.sensors.audio.automatic_contact_apply import resolve_registry
from sensetwin.sensors.audio.automatic_contact_acoustics import (
    derive_independent_automatic_contact_acoustics,
)
from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.automatic_contact_impact_motion import (
    MotionView, event_motion_window, momentum_matches,
)
from sensetwin.sensors.audio.automatic_contact_io import open_automatic_contacts
from sensetwin.sensors.audio.automatic_contact_impact_stream import (
    DIAGNOSTIC_CAPACITY, MotionImpactDetector,
)
from sensetwin.sensors.audio.automatic_contact_ports import (
    AutomaticContactPortContext,
)
from tests.sensors.audio.automatic_contact_fixtures import DT, policy, registry
from tests.sensors.audio.automatic_contact_v4_fixtures import (
    capture, measured, member, one, run,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    Sink, impact_events, moving, motion_record,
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


def _macro_closing_capture(*, later_speed=0.2771, later_relative=None,
                           later_post=(0.0, 0.0, 1.0), cross_macro=False,
                           delta=0.2, rise=0.02, peak_force=14.0,
                           momentum_impulse=None):
    count = 11 if cross_macro else 7
    mask = (1 << 10) | 1 if cross_macro else (1 << count) - 1
    impulse = rise if momentum_impulse is None else momentum_impulse
    summary = measured(mask, impulse=impulse, speed=0.0, count=count)
    dt = DT / count
    first = run(
        summary, first=0, impulse=0.001, rise=rise, peak=peak_force * dt,
        peak_index=0, peak_force=peak_force, speed=0.0,
        midpoint=(0.0, 0.0, 0.0))
    later = run(
        summary, first=10 if cross_macro else 4, impulse=4.15e-5,
        rise=4.15e-5, peak=4.15e-5,
        peak_index=10 if cross_macro else 4,
        peak_force=4.15e-5 / dt, speed=later_speed,
        midpoint=(0.0005, 0.0, 0.0))
    first.first_positive_relative_normal_speed_m_s = 0.0
    later.first_positive_relative_normal_speed_m_s = (
        later_speed if later_relative is None else later_relative)
    later.post_peak_relative_velocity_m_s = later_post
    return capture(1, (summary, (first, later)),
                   member_motion=motion_record(delta))


def test_first_positive_strength_uses_later_same_macro_closing():
    events, _ = impact_events(_macro_closing_capture())
    assert [event.payload["kind"] for event in events] == ["impact"]
    event = events[0].payload["event"]
    assert event.time_s == pytest.approx(0.01)
    assert event.position_m == pytest.approx((0.0, 0.0, 0.0))
    assert event.contact.impulse_ns == pytest.approx(0.02)
    assert event.v_impact_m_s == pytest.approx(0.2771)
    assert event.v_impact_source == "measured_relative_speed"


def test_macro_momentum_impulse_does_not_replace_event_rise():
    events, _ = impact_events(_macro_closing_capture(
        momentum_impulse=0.04, delta=0.4))
    assert [event.payload["kind"] for event in events] == ["impact"]
    event = events[0].payload["event"]
    assert event.contact.impulse_ns == pytest.approx(0.02)
    assert event.energy_j == pytest.approx(0.02 ** 2 / (2 * 0.1))
    assert event.v_impact_m_s == pytest.approx(0.2771)


def test_first_positive_strength_cannot_use_later_separation_speed():
    events, _ = impact_events(_macro_closing_capture(
        later_speed=0.0, later_post=(0.0, 0.0, 100.0)))
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_negative_relative_speed_is_not_directed_closing_evidence():
    events, _ = impact_events(_macro_closing_capture(
        later_speed=0.0, later_relative=-0.2771,
        later_post=(0.0, 0.0, 100.0)))
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_censored_normal_speed_does_not_reject_valid_closing():
    item = moving()
    item.pair_impact_runs[0].first_positive_closing_speed_m_s = 0.1
    item.pair_impact_runs[0].first_positive_relative_normal_speed_m_s = -1.0
    events, _ = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["impact"]


def test_closing_evidence_does_not_cross_macro_boundary():
    events, _ = impact_events(
        _macro_closing_capture(cross_macro=True),
        settings=policy(macro_separation_s=0.005))
    assert all(event.payload["kind"] != "impact" for event in events)


def test_multi_macro_capture_does_not_share_summary_momentum_impulse():
    summary = measured(0b100000001, impulse=0.2, speed=1.0)
    item = one(summary, run(summary, first=0),
               run(summary, first=8), duration=0.01)
    mapped = map_summary_batch(
        item, (member("A"), member("B")), registry(),
        policy(macro_separation_s=0.003)).rows[0]
    assert [candidate.momentum_impulse_ns
            for candidate in mapped.impact_candidates] == [None, None]


@pytest.mark.parametrize("speed,expected", ((0.05, "impact"),
                                            (0.049999, "push_onset")))
def test_same_macro_closing_threshold_is_inclusive(speed, expected):
    events, _ = impact_events(_macro_closing_capture(
        later_speed=speed, delta=0.1, rise=0.01, peak_force=10.0))
    assert [event.payload["kind"] for event in events] == [expected]


def test_same_macro_closing_still_requires_passive_motion():
    events, value = impact_events(_macro_closing_capture(delta=0.0))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert value.diagnostics.rejection_counts["motion"] == 1


def test_same_macro_closing_still_requires_passive_momentum():
    events, value = impact_events(_macro_closing_capture(delta=2.0))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert value.diagnostics.rejection_counts["momentum_residual"] == 1


def test_insufficient_macro_normal_impulse_rejects_impact():
    item = moving(delta=0.2)
    item.pair_summaries = (replace(
        item.pair_summaries[0], normal_impulse_ns=0.005),)
    events, value = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert value.diagnostics.rejection_counts["contact_strength"] == 1


def test_missing_measured_speed_is_rejected_despite_rise_momentum():
    item = _rise_candidate(moving(delta=0.2))
    run = item.pair_impact_runs[0]
    run.first_positive_closing_speed_m_s = 0.0
    run.first_positive_relative_normal_speed_m_s = 0.0
    run.post_peak_relative_velocity_m_s = (1.0, 0.0, 0.0)
    events, _ = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_missing_measured_speed_cannot_promote_peak_force():
    item = _rise_candidate(moving(delta=0.2))
    run = item.pair_impact_runs[0]
    run.first_positive_closing_speed_m_s = 0.0
    run.first_positive_relative_normal_speed_m_s = 0.0
    events, _ = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["push_onset"]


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


def test_real_v8_artifact_aggregates_only_target_macro_impact(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    folder = root / "outputs/sonic_collide_audio_collide_v8_fixed_lab/audio"
    if not (folder / "automatic_contacts.npz").exists():
        pytest.skip("real Sonic Collide artifact is not available")
    contacts = open_automatic_contacts(folder / "automatic_contacts.npz")
    batches = tuple(contacts.iter_batches())
    with open_observation_artifact(folder / "audio_observation.npz") as obs:
        objects = obs.scene.group_objects
    registry = resolve_registry(contacts.cfg, batches[:1])
    policy = contacts.manifest["policy"]
    ports = AutomaticContactPortContext(objects, policy)
    sink = Sink()
    detector = MotionImpactDetector(
        objects, registry, policy, sink, port_context=ports)
    candidates = []
    original = detector._candidate

    def observe(state, row, candidate, motion, batch):
        if (row.source_id == "automatic:specimen:support"
                and 15.0 <= candidate.first_contact_s <= 15.2):
            candidates.append(candidate)
        return original(state, row, candidate, motion, batch)

    monkeypatch.setattr(detector, "_candidate", observe)
    result = derive_independent_automatic_contact_acoustics(
        objects, batches, registry, policy, detector=detector,
        return_strikes=True)
    events = [record.payload["event"] for record in sink.events
              if record.payload["kind"] == "impact"
              and record.payload["source_id"] == "automatic:specimen:support"]
    assert len(events) == 1
    assert result.diagnostics["generated_strikes"] == 2
    assert len(candidates) == 2
    first, later = candidates
    assert first.first_contact_s == pytest.approx(15.1031666667)
    assert first.rise_impulse_ns == pytest.approx(0.0209264699)
    assert first.peak_force_n == pytest.approx(13.7409544)
    assert first.closing_speed_m_s == pytest.approx(0.2771089375)
    assert first.momentum_impulse_ns == pytest.approx(0.0439213775)
    assert later.rise_impulse_ns == pytest.approx(4.1502768e-5)
    assert later.closing_speed_m_s == pytest.approx(first.closing_speed_m_s)
    event = events[0]
    assert event.time_s == pytest.approx(first.first_contact_s)
    assert event.position_m == pytest.approx(first.midpoint_world_m)
    assert event.contact.impulse_ns == pytest.approx(first.rise_impulse_ns)
    assert event.v_impact_m_s == pytest.approx(first.closing_speed_m_s)
    assert event.v_impact_source == "measured_relative_speed"
    first_contact = next(record.payload["event"] for record in sink.events
                         if record.payload["kind"] == "impact"
                         and record.payload["source_id"]
                         == "automatic:left_finger:specimen")
    assert first_contact.time_s == pytest.approx(14.913166666666667)
    assert first_contact.v_impact_m_s == pytest.approx(0.324883402514559)
