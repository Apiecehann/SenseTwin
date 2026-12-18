"""Capture-local measured closing completes a real first contact onset."""
from dataclasses import asdict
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
from sensetwin.sensors.audio.automatic_contact_impact_closing import (
    precontact_closing,
)
from sensetwin.sensors.audio.automatic_contact_impact_motion import (
    MotionView, batch_motion,
)
from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts,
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
from tests.sensors.audio.automatic_contact_fixtures import DT
from tests.sensors.audio.automatic_contact_v4_fixtures import member
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    Sink, impact_events, moving,
)


def test_impact_detection_requires_motion():
    error = "v6 impact detection requires member_motion"
    with pytest.raises(ValueError, match=error):
        batch_motion(SimpleNamespace())


def _zero_speed(item):
    for run in item.pair_impact_runs:
        run.first_positive_closing_speed_m_s = 0.0
        run.first_positive_relative_normal_speed_m_s = 0.0
    return item


def _actuated_start(item, speed):
    hand = replace(member("A"), actuated=True)
    members = list(item.member_motion["members"])
    members[0] = {**members[0], "start_v_m_s": (0.0, 0.0, speed),
                  "max_delta_v_m_s": abs(speed) + 0.1}
    item.member_motion["members"] = tuple(members)
    return item, (hand, member("B"))


def test_precontact_closing_confirms_actuated_passive_impact():
    item = _zero_speed(moving(first=1, delta=0.2))
    item, scene = _actuated_start(item, 0.2)
    events, _ = impact_events(item, scene=scene)
    assert [event.payload["kind"] for event in events] == ["impact"]
    event = events[0].payload["event"]
    assert event.v_impact_m_s == pytest.approx(0.2)
    assert event.v_impact_source == "measured_relative_speed"


def test_unknown_precontact_motion_does_not_supply_closing():
    item = _zero_speed(moving(first=1, delta=0.2))
    item, scene = _actuated_start(item, 0.2)
    item.member_motion["source"] = "unknown"
    members = tuple({**item, "source": "unknown"}
                    for item in item.member_motion["members"])
    item.member_motion["members"] = members
    events, _ = impact_events(item, scene=scene)
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_separating_precontact_motion_does_not_supply_closing():
    item = _zero_speed(moving(first=1, delta=0.2))
    item, scene = _actuated_start(item, -0.2)
    events, _ = impact_events(item, scene=scene)
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_passive_pair_keeps_existing_closing_evidence_policy():
    item = _zero_speed(moving(first=1, delta=0.2))
    members = list(item.member_motion["members"])
    members[0] = {**members[0], "start_v_m_s": (0.0, 0.0, 0.2),
                  "max_delta_v_m_s": 0.3}
    item.member_motion["members"] = tuple(members)
    events, _ = impact_events(item)
    assert [event.payload["kind"] for event in events] == ["push_onset"]


def test_actuated_impact_still_requires_passive_linear_momentum():
    item = _zero_speed(moving(first=1, delta=0.2))
    item, scene = _actuated_start(item, 0.2)
    members = list(item.member_motion["members"])
    members[1] = {**members[1], "end_v_m_s": (0.0, 0.0, -1.0),
                  "max_delta_v_m_s": 1.0}
    item.member_motion["members"] = tuple(members)
    events, value = impact_events(item, scene=scene)
    assert [event.payload["kind"] for event in events] == ["push_onset"]
    assert value.diagnostics.rejection_counts["momentum_residual"] == 1


def test_precontact_closing_is_not_shared_with_later_candidate():
    item = _zero_speed(moving(first=1, delta=0.2))
    item, scene = _actuated_start(item, 0.2)
    motion = MotionView(batch_motion(item), frozenset(), DT)
    row = SimpleNamespace(member_a="A", member_b="B",
                          normal=(0.0, 0.0, 1.0), first_contact_s=DT)
    candidate = SimpleNamespace(
        first_contact_s=DT + 0.001, rise_duration_s=0.001,
        relative_normal_speed_m_s=0.0)
    assert precontact_closing(candidate, row, motion, DT) is candidate


def test_precontact_closing_requires_event_after_capture_start():
    item = _zero_speed(moving(first=1, delta=0.2))
    item, scene = _actuated_start(item, 0.2)
    motion = MotionView(batch_motion(item), frozenset(), DT)
    row = SimpleNamespace(member_a="A", member_b="B",
                          normal=(0.0, 0.0, 1.0), first_contact_s=0.0)
    candidate = SimpleNamespace(
        first_contact_s=0.0, rise_duration_s=0.001,
        relative_normal_speed_m_s=0.0)
    assert precontact_closing(candidate, row, motion, DT) is candidate


def test_real_v11_first_contact_uses_measured_precontact_closing():
    root = Path(__file__).resolve().parents[3]
    folder = root / "outputs/sonic_collide_audio_collide_v11_measured/audio"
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
    derive_independent_automatic_contact_acoustics(
        objects, batches, registry, policy, detector=detector)
    impacts = [record.payload["event"] for record in sink.events
               if record.payload["kind"] == "impact"]
    assert [event.time_s for event in impacts] == pytest.approx(
        [14.913166666666667, 15.094333333333335])
    first, second = impacts
    assert first.contact.port_a == "left_finger.block.face_plus0"
    assert first.contact.port_b == "specimen.block.face_minus1"
    assert first.contact.impulse_ns == pytest.approx(0.059614669531583786)
    assert first.contact.duration_s == pytest.approx(0.001)
    assert first.contact.peak_force_n == pytest.approx(65.0931625366211)
    assert first.v_impact_m_s == pytest.approx(0.3248807536639801)
    assert first.v_impact_source == "measured_relative_speed"
    assert first.contact.normal == pytest.approx(
        (-0.0006144866078222458, 0.9999993601624764,
         -0.0009497793673919993))
    assert second.contact.impulse_ns == pytest.approx(0.020401498302817345)
    assert second.v_impact_m_s == pytest.approx(0.20955181121826172)
    assert detector.diagnostics.impacts == 2
    records = [{"kind": "event", "time_s": record.time_s,
                "payload": {**record.payload,
                            "event": asdict(record.payload["event"])}}
               for record in sink.events if record.payload["kind"] == "impact"]
    audit = audit_events(
        records, batches[-1].time_s,
        {event.contact.port_a for event in impacts}
        | {event.contact.port_b for event in impacts},
        policy_thresholds(policy))
    assert audit["impact"] == 2 and audit["errors"] == []
