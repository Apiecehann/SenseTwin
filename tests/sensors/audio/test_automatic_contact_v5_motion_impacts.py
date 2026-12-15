"""Version-5 motion-first, bounded automatic impact detection."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_impact_evidence import (
    impact_candidates,
)
from sensetwin.sensors.audio.automatic_contact_impact_stream import (
    DIAGNOSTIC_CAPACITY, MotionImpactDetector,
)
from sensetwin.sensors.audio.automatic_contact_motion import MemberMotion
from sensetwin.sensors.audio.automatic_contact_summary_evidence import (
    Occupancy,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, policy, registry,
)
from tests.sensors.audio.automatic_contact_v4_fixtures import (
    capture, measured, member, motion_member, run,
)


class Sink:
    def __init__(self):
        self.events = []

    def append(self, event):
        self.events.append(event)

    def write_event(self, event):
        self.append(event)

    def write_chunk(self, chunk):
        self.append(chunk)


def detector(*, scene=None, settings=None):
    sink = Sink()
    value = MotionImpactDetector(
        (member("A"), member("B")) if scene is None else scene,
        registry(), policy() if settings is None else settings, sink)
    return value, sink


def prime(value):
    value.process(capture(0, member_motion=motion_record(0.0)))


def motion_record(delta, *, omega=0.0, source="measured"):
    members = tuple(motion_member(name, delta, omega=omega, source=source)
                    for name in ("A", "B"))
    return {"time_s": 0.0, "source": source, "members": members}


def moving(index=1, *, impulse=0.02, delta=None, first=0, count=4,
           omega=0.0):
    summary = measured((1 << count) - 1, impulse=impulse, speed=0.0,
                       count=count)
    delta = impulse * 10.0 if delta is None else delta
    return capture(index, (summary, (run(summary, first=first),)),
                   member_motion=motion_record(delta, omega=omega))


def impact_events(*items, scene=None, settings=None):
    value, sink = detector(scene=scene, settings=settings)
    prime(value)
    for item in items:
        value.process(item)
    return sink.events, value


def test_measured_motion_confirms_zero_closing_speed_impact():
    events, _ = impact_events(moving())
    assert [item.payload["kind"] for item in events] == ["impact"]
    event = events[0].payload["event"]
    assert event.time_s == pytest.approx(DT)
    assert event.energy_j == pytest.approx(0.02 ** 2 / (2 * 0.1))
    assert events[0].payload["telemetry"]["A"]["source"] == "measured"


def test_static_contact_is_push_onset_not_impact():
    events, _ = impact_events(moving(delta=0.0))
    assert [item.payload["kind"] for item in events] == ["push_onset"]


def test_uniform_sliding_has_no_velocity_change_and_no_impact():
    members = []
    for name, speed in (("A", 1.0), ("B", 0.0)):
        item = motion_member(name, 0.0)
        item["start_v_m_s"] = (speed, 0.0, 0.0)
        item["end_v_m_s"] = (speed, 0.0, 0.0)
        members.append(item)
    summary = measured(0b11, impulse=0.02, speed=1.0)
    item = capture(1, (summary, (run(summary),)), member_motion={
        "time_s": DT, "source": "body_state", "members": members})
    events, _ = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_angular_motion_gate_uses_angular_threshold():
    summary = measured(0b11, impulse=0.02, speed=0.0)
    item = capture(1, (summary, (run(summary),)),
                   member_motion=motion_record(0.0, omega=0.02))
    events, _ = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["impact"]


def test_actuated_hand_alone_cannot_trigger_impact():
    hand = SimpleNamespace(**vars(member("A")), actuated=True)
    item = moving()
    members = list(item.member_motion["members"])
    members[1] = motion_member("B", 0.0)
    item.member_motion["members"] = tuple(members)
    events, _ = impact_events(item, scene=(hand, member("B")))
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_actuated_hand_with_passive_motion_can_confirm_impact():
    hand = SimpleNamespace(**vars(member("A")), actuated=True)
    item = moving()
    members = list(item.member_motion["members"])
    members[0] = motion_member("A", 0.0)
    members[1] = motion_member("B", 0.0)
    members[1]["end_v_m_s"] = (0.0, 0.0, 0.2)
    members[1]["max_delta_v_m_s"] = 0.2
    item.member_motion["members"] = tuple(members)
    events, _ = impact_events(item, scene=(hand, member("B")))
    assert len(events) == 1


def test_velocity_gate_includes_exact_threshold():
    events, _ = impact_events(moving(impulse=0.0002, delta=0.002))
    assert [event.payload["kind"] for event in events] == ["impact"]


def test_sustained_push_emits_one_onset_and_no_impact():
    events, _ = impact_events(moving(1, delta=0.0), moving(2, delta=0.0))
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_external_sink_derive_returns_no_strike_list():
    from sensetwin.sensors.audio.automatic_contact_acoustics import (
        derive_independent_automatic_contact_acoustics,
    )
    sink = Sink()
    result = derive_independent_automatic_contact_acoustics(
        (member("A"), member("B")), (capture(0), moving(1)), registry(),
        policy(), impact_sink=sink)
    assert result.strikes == ()
    assert [event.payload["kind"] for event in sink.events] == ["impact"]


def test_left_truncated_motion_is_counted_and_not_emitted():
    value, sink = detector()
    value.process(moving(index=0))
    assert [event.payload["kind"] for event in sink.events] == ["push_onset"]
    assert value.diagnostics.left_truncated_motion == 2
    assert len(value.diagnostics.recent) <= DIAGNOSTIC_CAPACITY


def test_one_capture_lookahead_confirms_contact_after_motion():
    empty = measured(0b11, impulse=0.0, speed=0.0)
    first = capture(1, (empty, ()), member_motion=motion_record(0.2))
    events, value = impact_events(first, moving(index=2, delta=0.0))
    assert [event.payload["kind"] for event in events] == ["impact"]
    assert value.diagnostics.lookahead_used == 1


def test_motion_older_than_one_capture_cannot_confirm():
    empty = measured(0b11, impulse=0.0, speed=0.0)
    first = capture(1, (empty, ()), member_motion=motion_record(0.2))
    events, _ = impact_events(first, capture(2), moving(index=3, delta=0.0))
    assert all(event.payload["kind"] != "impact" for event in events)


def test_momentum_residual_rejects_unrelated_motion():
    events, value = impact_events(moving(delta=2.0))
    assert all(event.payload["kind"] != "impact" for event in events)
    assert ("momentum_residual", "automatic:A:B") in (
        value.diagnostics.recent)


def test_tangential_post_peak_velocity_fails_directional_normal_cos():
    item = moving()
    item.pair_impact_runs[0].post_peak_relative_velocity_m_s = (1.0, 0.0, 0.0)
    events, _ = impact_events(item)
    assert all(event.payload["kind"] != "impact" for event in events)


def test_nonpositive_relative_normal_speed_fails_sign_confirmation():
    item = moving()
    item.pair_impact_runs[0].first_positive_relative_normal_speed_m_s = -1.0
    events, _ = impact_events(item)
    assert all(event.payload["kind"] != "impact" for event in events)


def test_macro_release_clears_confirmed_latch():
    events, _ = impact_events(
        moving(1), capture(2), capture(3), moving(4),
        settings=policy(macro_separation_s=0.02))
    assert [event.time_s for event in events] == pytest.approx([DT, 4 * DT])


def test_event_time_uses_half_open_first_contact_substep():
    events, _ = impact_events(moving(first=2))
    assert events[0].time_s == pytest.approx(DT + 2 * DT / 4)


def test_recent_diagnostics_are_fixed_size():
    value, sink = detector()
    prime(value)
    summary = measured(0b1, impulse=0.02, speed=0.0)
    item = capture(1, (summary, (run(summary),)),
                   member_motion=motion_record(0.0))
    for index in range(100):
        item.sample_index = index + 1
        item.time_s = (index + 2) * DT
        item.pair_impact_runs[0].sample_index = index + 1
        value.process(item)
    assert len(value.diagnostics.recent) == DIAGNOSTIC_CAPACITY
    assert len(sink.events) == 1


def test_pair_state_does_not_grow_with_repeated_captures():
    value, _ = detector()
    prime(value)
    summary = measured(0b1, impulse=0.02, speed=0.0)
    item = capture(1, (summary, (run(summary),)),
                   member_motion=motion_record(0.0))
    for index in range(1000):
        item.sample_index = index + 1
        item.time_s = (index + 2) * DT
        item.pair_impact_runs[0].sample_index = index + 1
        value.process(item)
    assert len(value.states) == 1


def test_motion_map_is_built_once_per_batch(monkeypatch):
    from sensetwin.sensors.audio import (
        automatic_contact_impact_stream as stream,
    )

    calls = []
    original_view = stream.MotionView
    original_map = stream.map_summary_batch

    def view(*args):
        calls.append(args)
        return original_view(*args)

    def mapping(*args, **kwargs):
        mapped = original_map(*args, **kwargs)
        if not mapped.rows:
            return mapped
        rows = tuple(SimpleNamespace(**{**vars(mapped.rows[0]),
                                        "source_id": f"pair-{index}"})
                     for index in range(100))
        return SimpleNamespace(**{**vars(mapped), "rows": rows})

    monkeypatch.setattr(stream, "MotionView", view)
    monkeypatch.setattr(stream, "map_summary_batch", mapping)
    value, _sink = detector()
    prime(value)
    value.process(moving())
    assert len(calls) == 1


def test_candidate_scan_is_single_pass_over_contributions(monkeypatch):
    contributions = [SimpleNamespace(first_substep=index)
                     for index in reversed(range(1000))]
    occupancy = Occupancy((1 << 1000) - 1, 1000, 0.001,
                          0, 999, 1.0, 0.0, 0.0)
    calls = []
    monkeypatch.setattr(
        "sensetwin.sensors.audio.automatic_contact_impact_evidence."
        "_candidate", lambda *args: calls.append(args))
    impact_candidates(occupancy, contributions, 0.0, 0.02)
    assert len(calls) == 1000


def test_missing_member_motion_fails_closed():
    value, sink = detector()
    item = batch(1, time_s=DT)
    with pytest.raises(ValueError, match="member_motion"):
        value.process(item)
    assert not sink.events


def test_member_motion_record_is_accepted_directly():
    summary = measured(0b1, impulse=0.02, speed=0.0)
    record = motion_record(0.2)
    members = tuple(MemberMotion(**item) for item in record["members"])
    item = capture(1, (summary, (run(summary),)))
    from sensetwin.sensors.audio.automatic_contact_motion import MotionRecord
    item.member_motion = MotionRecord(DT, "body_state", members)
    events, _ = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["impact"]
