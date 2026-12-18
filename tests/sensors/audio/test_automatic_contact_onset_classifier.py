"""First-onset consumption and actuation-specific impact regressions."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_impact_motion import (
    MAX_RESIDUAL, MotionView, expected_scale, measured_passive_momentum,
    momentum_matches, residual_limit,
)
from sensetwin.sensors.audio.automatic_contact_motion import MemberMotion
from sensetwin.sensors.audio.automatic_contact_mapping import capture_evidence
from sensetwin.sensors.audio.automatic_contact_ports import authored_ports
from tests.sensors.audio.automatic_contact_v4_fixtures import (
    capture, derive, measured, member, motion_member, run,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, contact, objects, policy, registry, reversed_contact,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    detector, impact_events, moving, motion_record,
)


def _onset_capture(*, delta=0.2, weak=0.001, index=1):
    summary = measured(0b11, impulse=0.02, speed=1.0)
    weak = run(summary, first=0, impulse=weak, rise=weak)
    strong = run(summary, first=1, impulse=0.02, rise=0.02)
    return capture(index, (summary, (weak, strong)),
                   member_motion=motion_record(delta))


def _empty_onset(*, impulse=0.02, delta=0.2, index=1):
    summary = measured(0b11, impulse=impulse, speed=1.0)
    return capture(index, (summary, ()),
                   member_motion=motion_record(delta))


def test_strength_failure_consumes_onset_before_stronger_candidate():
    events, value = impact_events(_onset_capture())
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert events[0].time_s == pytest.approx(0.01)
    assert value.diagnostics.rejection_counts["contact_strength"] == 1
    assert value.diagnostics.rejection_counts["latched"] == 1


def test_push_onset_cannot_be_upgraded_by_later_strong_candidate():
    events, value = impact_events(_onset_capture(delta=0.0, weak=0.02))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert value.diagnostics.rejection_counts["motion"] == 1
    assert value.diagnostics.rejection_counts["latched"] == 1


def _closing_capture(index, *, impulse, rise, peak_force, closing,
                     first=0, count=4, delta=0.2):
    summary = measured((1 << count) - 1, impulse=impulse, speed=closing,
                       count=count)
    witness = run(
        summary, first=first, impulse=rise, rise=rise,
        peak=peak_force * DT / count,
        peak_index=first, peak_force=peak_force, speed=closing,
        midpoint=(0.001, 0.0, 0.0) if index == 2 else (0.0, 0.0, 0.0))
    witness.first_positive_relative_normal_speed_m_s = closing
    return capture(index, (summary, (witness,)),
                   member_motion=motion_record(delta))


def test_cross_capture_macro_shares_closing_and_cumulative_momentum():
    first = _closing_capture(
        1, impulse=0.02, rise=0.02, peak_force=20.0, closing=0.0)
    later = _closing_capture(
        2, impulse=0.001, rise=0.001, peak_force=7.0, closing=0.2, delta=0.01)
    events, value = impact_events(first, later)
    assert [event.payload["kind"] for event in events] == ["impact"]
    event = events[0].payload["event"]
    assert event.time_s == pytest.approx(0.01)
    assert event.position_m == pytest.approx((0.0, 0.0, 0.0))
    assert event.contact.impulse_ns == pytest.approx(0.02)
    assert event.energy_j == pytest.approx(0.02 ** 2 / (2 * 0.1))
    assert event.v_impact_m_s == pytest.approx(0.2)
    assert value.diagnostics.lookahead_used == 1
    assert value.diagnostics.push_onsets == 0
    assert value.diagnostics.rejection_counts["latched"] == 1
    value.finalize()
    assert [event.payload["kind"] for event in value.sink.events] == [
        "impact"]


def test_cross_capture_later_strength_cannot_promote_weak_first_run():
    first = _closing_capture(
        1, impulse=0.001, rise=0.001, peak_force=7.0, closing=0.0)
    later = _closing_capture(
        2, impulse=0.02, rise=0.02, peak_force=20.0, closing=0.2)
    events, value = impact_events(first, later)
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert events[0].time_s == pytest.approx(0.01)
    assert value.diagnostics.lookahead_used == 0
    assert value.diagnostics.rejection_counts["latched"] == 1


def test_cross_capture_closing_cannot_cross_macro_boundary():
    first = _closing_capture(
        1, impulse=0.02, rise=0.02, peak_force=20.0, closing=0.0)
    later = _closing_capture(
        2, impulse=0.001, rise=0.001, peak_force=7.0, closing=0.2, first=2)
    events, value = impact_events(
        first, later, settings=policy(macro_separation_s=0.001))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert events[0].time_s == pytest.approx(0.01)
    assert value.diagnostics.lookahead_used == 1
    assert value.diagnostics.impacts == 0


def test_actuated_push_is_not_delayed_for_closing():
    hand = replace(member("A"), actuated=True)
    first = _closing_capture(
        1, impulse=0.02, rise=0.02, peak_force=20.0, closing=0.0)
    events, value = impact_events(first, scene=(hand, member("B")))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert value.diagnostics.lookahead_used == 0


def test_derive_finalize_flushes_single_uncompleted_closing_onset():
    item = _closing_capture(
        1, impulse=0.02, rise=0.02, peak_force=20.0, closing=0.0)
    result = derive((item,))
    assert result.strikes == ()
    assert result.diagnostics["push_onsets"] == 1


def test_finalize_is_safe_for_empty_detector():
    value, sink = detector()
    value.finalize()
    value.finalize()
    assert sink.events == []


def test_deferred_strength_failure_backdates_original_onset_push():
    events, value = impact_events(
        _empty_onset(), _onset_capture(index=2))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert events[0].time_s == pytest.approx(0.01)
    assert value.diagnostics.lookahead_used == 1


def test_deferred_onset_without_next_candidate_backdates_push():
    events, value = impact_events(
        _empty_onset(), _empty_onset(delta=0.0, index=2))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert events[0].time_s == pytest.approx(0.01)
    assert value.diagnostics.lookahead_used == 1


def test_absent_next_capture_flushes_deferred_original_push():
    events, value = impact_events(_empty_onset(), capture(2))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert events[0].time_s == pytest.approx(0.01)
    assert value.diagnostics.lookahead_used == 0


def test_stale_motion_cannot_confirm_later_impact():
    events, value = impact_events(
        _empty_onset(), capture(2), moving(index=3))
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert events[0].time_s == pytest.approx(0.01)
    assert value.diagnostics.impacts == 0


def test_one_capture_lookahead_confirms_only_one_impact():
    events, value = impact_events(
        _empty_onset(), _onset_capture(index=2, weak=0.02))
    assert [event.payload["kind"] for event in events] == ["impact"]
    assert events[0].time_s == pytest.approx(0.02)
    assert value.diagnostics.lookahead_used == 1
    assert value.diagnostics.push_onsets == 0


def test_friction_continues_after_push_onset_latch():
    items = []
    for index in (1, 2):
        item = moving(index, delta=0.0)
        summary = replace(
            item.pair_summaries[0], friction_work_j=0.001,
            slip_distance_m=0.05, slip_speed_m_s=0.05 / item.duration_s,
            tangential_impulse_ns=(0.01, 0.0, 0.0))
        item.pair_summaries = (summary,)
        items.append(item)
    result = derive(items)
    assert len(result.strikes) == 0
    assert result.diagnostics["push_onsets"] == 1
    assert result.friction_sources
    assert any(item.slip_distance_m > 0.0 for item in result.friction_sources)
    assert any(item.power_w > 0.0 for item in result.friction_sources)


def _motion(name, delta):
    values = motion_member(name, 0.0)
    values.update(end_v_m_s=(0.0, 0.0, delta), max_delta_v_m_s=abs(delta))
    return MemberMotion(**values)


def _view(*, passive=("A", "B"), static=(), actuated=(), delta_a=0.1,
          delta_b=-0.1, missing=()):
    members = []
    for name, delta in (("A", delta_a), ("B", delta_b)):
        if name not in missing:
            members.append(_motion(name, delta))
    record = SimpleNamespace(members=tuple(members))
    return MotionView(record, passive, 1.0, static=static, actuated=actuated)


def _row(*, static_a=False, static_b=False, mass_a=0.2, mass_b=0.2):
    return SimpleNamespace(
        member_a="A", member_b="B", static_a=static_a, static_b=static_b,
        mass_a=mass_a, mass_b=mass_b, normal=(0.0, 0.0, 1.0),
        normal_world=(0.0, 0.0, -1.0))


def _candidate():
    return SimpleNamespace(
        rise_impulse_ns=0.02, first_contact_s=0.99, rise_duration_s=0.01,
        normal_world=(0.0, 0.0, -1.0))


def test_actuated_expected_scale_excludes_hand_mass():
    row = _row(mass_a=100.0)
    view = _view(passive=("B",), actuated=("A",), delta_a=5.0, delta_b=0.1)
    assert expected_scale(_candidate(), row, view) == pytest.approx(0.1)
    assert momentum_matches(_candidate(), row, view, 0.02)
    assert residual_limit(row, view) == 1.0


def test_static_missing_member_is_not_actuated_and_keeps_half_residual():
    row = _row(static_a=True, mass_a=100.0)
    view = _view(passive=("B",), static=("A",), delta_b=0.16, missing=("A",))
    assert expected_scale(_candidate(), row, view) == pytest.approx(0.1)
    assert residual_limit(row, view) == MAX_RESIDUAL
    assert not momentum_matches(_candidate(), row, view, 0.02)


def test_static_passive_expected_scale_uses_passive_mass():
    row = _row(static_a=True, mass_a=100.0)
    view = _view(passive=("B",), static=("A",), delta_b=0.1, missing=("A",))
    assert expected_scale(_candidate(), row, view) == pytest.approx(0.1)
    assert momentum_matches(_candidate(), row, view, 0.02)


def test_free_free_expected_scale_keeps_inverse_mass_sum():
    row = _row()
    view = _view(delta_a=-0.1, delta_b=0.1)
    assert expected_scale(_candidate(), row, view) == pytest.approx(0.2)
    assert momentum_matches(_candidate(), row, view, 0.02)


def test_momentum_uses_canonical_row_normal_not_raw_shape_normal():
    row = _row()
    view = _view(passive=("B",), actuated=("A",), delta_a=5.0, delta_b=0.1)
    assert measured_passive_momentum(row, view) == pytest.approx(0.1)


def test_reversed_shape_endpoints_preserve_impact_and_raw_closing_rule():
    summary = measured(0b11, impulse=0.02, speed=1.0,
                       normal=(0.0, 0.0, -1.0))
    witness = run(summary, normal=(0.0, 0.0, -1.0))
    members = []
    for name, delta in (("A", 0.1), ("B", -0.1)):
        values = motion_member(name, 0.0)
        values.update(end_v_m_s=(0.0, 0.0, delta),
                      max_delta_v_m_s=abs(delta))
        members.append(values)
    item = capture(1, (summary, (witness,)),
                   member_motion={"time_s": 0.0, "source": "measured",
                                  "members": tuple(members)})
    events, _ = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["impact"]
    assert events[0].payload["event"].v_impact_source == (
        "measured_relative_speed")


def test_reversed_raw_endpoints_preserve_measured_closing_speed():
    settings = policy()
    ports = authored_ports(objects(), settings)
    raw = contact(midpoint=(0.0005, 0.0, 0.0))
    first = batch(1, (raw,))
    moved = contact(midpoint=(0.0005, 0.0, 0.0005))
    second = batch(2, (reversed_contact(moved),), b=(0.0, 0.0, 0.0005))
    previous = capture_evidence(first, registry(), ports, settings)
    current = capture_evidence(second, registry(), ports, settings,
                               previous=previous)
    assert current.contacts[0].key == previous.contacts[0].key
    assert current.contacts[0].speed_m_s == pytest.approx(0.05)
