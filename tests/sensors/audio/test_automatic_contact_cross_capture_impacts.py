"""Real cross-capture macro evidence regression for Sonic Collide."""
from dataclasses import asdict
from pathlib import Path

import pytest

from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from sensetwin.sensors.audio.automatic_contact_apply import resolve_registry
from sensetwin.sensors.audio.automatic_contact_acoustics import (
    derive_independent_automatic_contact_acoustics,
)
from sensetwin.sensors.audio.automatic_contact_impact_stream import (
    MotionImpactDetector,
)
from sensetwin.sensors.audio.automatic_contact_ports import (
    AutomaticContactPortContext,
)
from scripts.benchmark_sonic_collide_events import (
    audit_events, policy_thresholds,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import Sink


def test_real_v9_cross_capture_macro_keeps_target_measured_impact():
    root = Path(__file__).resolve().parents[3]
    folder = root / "outputs/sonic_collide_audio_collide_v9_fixed_fast/audio"
    if not (folder / "automatic_contacts.npz").exists():
        pytest.skip("real Sonic Collide artifact is not available")
    from tests.sensors.audio.automatic_contact_reader_fixtures import (
        open_recorded_capture,
    )
    contacts = open_recorded_capture(folder / "automatic_contacts.npz")
    if contacts is None:
        return
    batches = tuple(contacts.iter_batches())
    with open_observation_artifact(folder / "audio_observation.npz") as obs:
        objects = obs.scene.group_objects
    registry = resolve_registry(contacts.cfg, batches[:1])
    policy = contacts.manifest["policy"]
    ports = AutomaticContactPortContext(objects, policy)
    sink = Sink()
    detector = MotionImpactDetector(
        objects, registry, policy, sink, port_context=ports)
    result = derive_independent_automatic_contact_acoustics(
        objects, batches, registry, policy, detector=detector,
        return_strikes=True)
    impacts = [record.payload["event"] for record in sink.events
               if record.payload["kind"] == "impact"]
    assert len(impacts) == 2
    first, event = impacts
    assert first.time_s == pytest.approx(14.913166666666667)
    assert first.contact.port_a == "left_finger.block.face_plus0"
    assert first.contact.port_b == "specimen.block.face_minus1"
    assert first.v_impact_m_s == pytest.approx(0.3248807536639801)
    assert event.time_s == pytest.approx(15.094333333333335)
    assert event.contact.port_a == "specimen.block.face_plus1"
    assert event.contact.port_b == "support.block.face_minus1"
    assert event.contact.impulse_ns == pytest.approx(0.020401498302817345)
    assert event.v_impact_m_s == pytest.approx(0.20955181121826172)
    mass_a, mass_b = 0.3879504, 0.06482146666666669
    reduced = mass_a * mass_b / (mass_a + mass_b)
    assert event.energy_j == pytest.approx(
        event.contact.impulse_ns ** 2 / (2 * reduced))
    assert result.diagnostics["generated_strikes"] == 2
    assert result.diagnostics["push_onsets"] == 3
    actuated = [record for record in sink.events
                if record.payload["source_id"] in {
                    "automatic:left_finger:specimen",
                    "automatic:right_finger:specimen"}]
    assert [record.payload["kind"] for record in actuated] == [
        "impact", "push_onset"]


def test_real_v12_second_impact_aggregates_strength_not_event_measure(
        monkeypatch):
    root = Path(__file__).resolve().parents[3]
    folder = root / "outputs/sonic_collide_audio_collide_v12_substep/audio"
    if not (folder / "automatic_contacts.npz").exists():
        pytest.skip("real Sonic Collide artifact is not available")
    from tests.sensors.audio.automatic_contact_reader_fixtures import (
        open_recorded_capture,
    )
    contacts = open_recorded_capture(folder / "automatic_contacts.npz")
    if contacts is None:
        return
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
                and 15.0 <= candidate.first_contact_s <= 15.2
                and candidate.first_substep == 192):
            candidates.append(candidate)
        return original(state, row, candidate, motion, batch)

    monkeypatch.setattr(detector, "_candidate", observe)
    result = derive_independent_automatic_contact_acoustics(
        objects, batches, registry, policy, detector=detector,
        return_strikes=True)
    impacts = [record.payload["event"] for record in sink.events
               if record.payload["kind"] == "impact"]
    assert len(impacts) == 2
    first, event = impacts
    assert first.time_s == pytest.approx(14.913166666666667)
    assert first.contact.impulse_ns == pytest.approx(0.05963151156902313)
    assert first.v_impact_m_s == pytest.approx(0.32488340251691794)
    assert event.time_s == pytest.approx(15.098666666666668)
    assert event.contact.port_a == "specimen.block.face_plus1"
    assert event.contact.port_b == "support.block.face_minus1"
    assert event.contact.impulse_ns == pytest.approx(0.00987302977591753)
    assert event.contact.peak_force_n == pytest.approx(9.51224136352539)
    assert event.qualification_impulse_ns == pytest.approx(0.045285370200872)
    assert event.qualification_peak_force_n == pytest.approx(14.317481040955)
    assert event.qualification_closing_speed_m_s == pytest.approx(
        0.6012129200550674)
    assert event.closing_speed_source == "measured_body_state_precontact"
    assert event.v_impact_m_s == pytest.approx(0.6012129200550674)
    assert event.position_m == pytest.approx(
        (0.5163564682006836, -0.009992912411689758, 0.0010685836896300316))
    assert event.contact.normal == pytest.approx(
        (-2.395361266247362e-06, 0.9999998105341091, 0.0006155696614300692))
    mass_a, mass_b = 0.3879504, 0.06482146666666669
    reduced = mass_a * mass_b / (mass_a + mass_b)
    assert event.energy_j == pytest.approx(
        event.contact.impulse_ns ** 2 / (2 * reduced))
    assert result.diagnostics["generated_strikes"] == 2
    assert len(candidates) == 2
    initial, merged = candidates
    assert initial.qualification_impulse_ns == pytest.approx(0.011416632682085)
    assert initial.qualification_peak_force_n == pytest.approx(9.512241363525)
    assert merged.qualification_impulse_ns == pytest.approx(0.045285370200872)
    assert merged.qualification_peak_force_n == pytest.approx(14.317481040955)
    assert merged.momentum_impulse_ns == pytest.approx(0.045285370200872)
    assert merged.rise_impulse_ns == pytest.approx(initial.rise_impulse_ns)
    records = [_audit_record(record) for record in sink.events
               if record.payload["kind"] == "impact"]
    audit = audit_events(
        records, batches[-1].time_s,
        {event.contact.port_a for event in impacts}
        | {event.contact.port_b for event in impacts},
        policy_thresholds(policy))
    assert audit["impact"] == 2 and audit["errors"] == []


def _audit_record(record):
    return {"kind": "event", "time_s": record.time_s,
            "payload": {**record.payload,
                        "event": asdict(record.payload["event"])}}


def _confirmed_captures(first_step, rise):
    from tests.sensors.audio.automatic_contact_v4_fixtures import capture
    from tests.sensors.audio.test_automatic_contact_macro_strength import (
        _strength_pair,
    )
    from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
        motion_record,
    )
    first = capture(0, member_motion=motion_record(0.0))
    rows = (first, *_strength_pair(later_first=first_step))
    rows[-1].pair_impact_runs[0].rise_normal_impulse_ns = rise
    rows[-1].pair_impact_runs[0].first_positive_normal_impulse_ns = rise
    for row in rows:
        row.shape_labels = dict(enumerate(row.shape_labels))
    return rows


@pytest.mark.parametrize("step,rise,expected", [
    (0, 0.006, 0.0200),
    (1, 0.006, 0.0225),
    (1, 0.002, 0.0275),
])
def test_cross_capture_impact_commits_once_at_confirming_substep(
        step, rise, expected):
    from sensetwin.sensors.audio.online_pbr import ContactIntervals
    from tests.sensors.audio.test_automatic_contact_v5_stream_apply import (
        ContactReader, ObservationReader, StreamingApplyTransformer,
        ContactWindow,
    )

    rows = _confirmed_captures(step, rise)
    reader = ContactReader((ContactWindow(0, 3, 0, 3, rows, 0),))
    sink = Sink()
    intervals = ContactIntervals(reader, sink, Sink())
    windows = tuple(intervals.apply(row, _scene) for row in rows)
    assert not windows[0].events and not windows[1].events
    record, = sink.events
    assert record.payload["onset_s"] == pytest.approx(0.01)
    event, = windows[2].events
    assert event.time_s == pytest.approx(expected)
    assert event.contact.time_s == event.time_s
    assert event.contact.impulse_ns == pytest.approx(0.006)
    assert event.energy_j == pytest.approx(0.006 ** 2 / 0.2)
    local, = windows[2].observation.events
    assert local.time_s == pytest.approx(expected - 0.02)
    whole = StreamingApplyTransformer(
        ObservationReader(), reader, Sink(), Sink())
    grouped, = whole.iter_windows()
    assert grouped.events == (event,)


def _scene(dt, start, stop):
    from tests.sensors.audio.test_automatic_contact_v5_stream_apply import (
        CausalSceneObservation, ObservationReader,
    )
    return CausalSceneObservation(
        "group_impact", dt, stop - start, 0, contact_mu=0.35,
        group_objects=ObservationReader().scene)
