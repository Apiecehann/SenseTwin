"""Unloaded summaries provide motion lookahead without acoustic evidence."""
from types import SimpleNamespace

from sensetwin.sensors.audio import (
    automatic_contact_acoustics_mapping as mapping,
)
from sensetwin.sensors.audio.automatic_contact_acoustics import (
    derive_independent_automatic_contact_acoustics,
)
from sensetwin.sensors.audio.automatic_contact_impact_witness import (
    unloaded_motion_witnesses,
)
from sensetwin.sensors.audio.automatic_contact_summary_evidence import (
    summary_evidence_batch,
)
from sensetwin.sensors.audio.automatic_contact_world import world_batch
from tests.sensors.audio.automatic_contact_fixtures import DT, policy, registry
from tests.sensors.audio.automatic_contact_v4_fixtures import (
    capture, derive, measured, member,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    Sink, detector, impact_events, motion_record, moving,
)


def unloaded(index=1, *, delta=0.2, world=0, motion=None):
    summary = measured(0b11, impulse=0.0, speed=0.0,
                       midpoint=(1.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0))
    summary = SimpleNamespace(**{
        **vars(summary), "world": world, "slip_distance_m": 0.1})
    return capture(index, (summary, ()), member_motion=(
        motion_record(delta) if motion is None else motion))


def test_unloaded_witness_is_zero_impulse_and_has_no_ports():
    item = unloaded()
    rows = unloaded_motion_witnesses(item, (member("A"), member("B")),
                                    registry())
    assert len(rows) == 1
    row = rows[0]
    assert row.source_id == "automatic:A:B"
    assert row.normal_impulse_ns == 0.0
    assert (row.port_a, row.port_b) == ("", "")
    assert row.start_s == DT
    assert row.first_contact_s == DT


def test_unloaded_invalid_geometry_never_enters_port_matching(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unloaded geometry must not map acoustic ports")

    monkeypatch.setattr(mapping, "_map_one", forbidden)
    events, value = impact_events(unloaded())
    assert events == []
    assert value.diagnostics.impacts == 0
    assert value.diagnostics.push_onsets == 0
    assert value.states["automatic:A:B"].pending is not None


def test_unloaded_capture_alone_has_no_strike_or_friction():
    sink = Sink()
    result = derive_independent_automatic_contact_acoustics(
        (member("A"), member("B")), (unloaded(),), registry(), policy(),
        impact_sink=sink, return_strikes=True)
    assert result.strikes == ()
    assert result.friction_sources == ()
    assert result.sustained_pairs == ()
    assert sink.events == []


def test_next_positive_impulse_emits_real_impact_from_lookahead():
    result = derive((unloaded(), moving(index=2, delta=0.0)))
    assert len(result.strikes) == 1
    assert result.strikes[0].contact.port_a == "A.face.p"
    assert result.strikes[0].contact.port_b == "B.face.p"
    assert result.diagnostics["lookahead_used"] == 1
    assert result.diagnostics["generated_strikes"] == 1


def test_current_motion_takes_precedence_over_unloaded_witness():
    events, value = impact_events(
        unloaded(delta=2.0), moving(index=2, delta=0.2))
    assert [event.payload["kind"] for event in events] == ["impact"]
    assert value.diagnostics.lookahead_used == 0


def test_unloaded_pending_expires_after_one_capture():
    events, value = impact_events(
        unloaded(), capture(2), moving(index=3, delta=0.0))
    assert [event.payload["kind"] for event in events] != ["impact"]
    assert value.diagnostics.impacts == 0
    assert value.states["automatic:A:B"].pending is None


def test_real_contact_after_witness_never_emits_witness_ports():
    summary = measured(0b11, impulse=0.02, speed=0.0)
    item = capture(2, (summary, ()), member_motion=motion_record(0.0))
    events, value = impact_events(unloaded(), item)
    assert events == []
    assert value.diagnostics.lookahead_used == 1
    assert value.states["automatic:A:B"].pending.row.port_a == "A.face.p"


def test_mixed_world_batch_does_not_create_cross_world_witness():
    first = unloaded(world=0)
    second = unloaded(world=1)
    first.pair_summaries += second.pair_summaries
    assert unloaded_motion_witnesses(
        first, (member("A"), member("B")), registry()) == ()


def test_world_batch_keeps_only_selected_world_witness():
    first = unloaded(world=0)
    second = unloaded(world=1)
    first.pair_summaries += second.pair_summaries
    selected = world_batch(first, 1)
    rows = unloaded_motion_witnesses(
        selected, (member("A"), member("B")), registry())
    assert len(rows) == 1
    assert rows[0].source_id == "automatic:A:B"


def test_detector_does_not_reuse_pending_motion_across_worlds():
    value, sink = detector()
    value.process(capture(0, member_motion=motion_record(0.0)))
    value.process(world_batch(unloaded(world=0), 0))
    item = moving(index=2, delta=0.0)
    item.pair_summaries = tuple(
        type(row)(**{**vars(row), "world": 1})
        for row in item.pair_summaries)
    item.pair_impact_runs = tuple(
        SimpleNamespace(**{**vars(row), "world": 1})
        for row in item.pair_impact_runs)
    item.body_world = {10: 1, 11: 1, -1: 1}
    value.process(world_batch(item, 1))
    assert value.diagnostics.impacts == 0
    assert value.diagnostics.lookahead_used == 0
    assert all(event.payload["kind"] != "impact" for event in sink.events)


def test_unknown_member_motion_cannot_use_unloaded_lookahead():
    motion = motion_record(0.2)
    members = list(motion["members"])
    members[0]["source"] = "unknown"
    motion["members"] = tuple(members)
    events, value = impact_events(
        unloaded(motion=motion), moving(index=2, delta=0.0))
    assert value.diagnostics.impacts == 0
    assert value.diagnostics.lookahead_used == 0
    assert all(event.payload["kind"] != "impact" for event in events)


def test_friction_excitation_is_not_a_silent_motion_witness():
    item = unloaded()
    excited = SimpleNamespace(**{
        **vars(item.pair_summaries[0]), "friction_work_j": 0.01})
    item.pair_summaries = (excited,)
    assert unloaded_motion_witnesses(
        item, (member("A"), member("B")), registry()) == ()


def test_unloaded_summary_evidence_stays_unmapped():
    item = unloaded()
    evidence = summary_evidence_batch(item)
    mapped = mapping.map_summary_batch(
        evidence, (member("A"), member("B")), registry(),
        policy())
    assert mapped.rows == ()
    assert mapped.ignored_contacts == ((0, 1),)
