"""World selection, coordinate frames and applied event attribution."""
from dataclasses import (
    replace,
)
from types import (
    SimpleNamespace,
)
import pytest
from sensetwin.sensors.audio.automatic_contact_apply_window import (
    _event_times, apply_automatic_contact_window,
)
from sensetwin.sensors.audio.automatic_contact_io import (
    save_automatic_contacts,
)
from tests.sensors.audio.automatic_contact_reader_fixtures import (
    load_automatic_contacts,
)
from sensetwin.sensors.audio.pbr_engine.core.acoustic_frame import (
    AcousticFrame,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, contact,
)
from tests.sensors.audio.test_automatic_contact_apply import (
    cfg, member, event, observation, artifact, static_captures,
)


def _mixed_capture(index):
    second = SimpleNamespace(**{**contact(shape0=2, shape1=3, body0=12,
                                          body1=13).__dict__, "world": 1})
    poses = tuple(SimpleNamespace(world=world, body_id=body,
                                  position_world_m=(0, 0, 0),
                                  quaternion_world_xyzw=(0, 0, 0, 1))
                  for body, world in ((10, 0), (11, 0), (12, 1), (13, 1)))
    return SimpleNamespace(**{**batch(index).__dict__,
        "contacts": (contact(), second), "contact_body_poses": poses,
        "event_body_poses": poses,
        "shape_labels": {0: "A0.shape", 1: "B0.shape",
                         2: "A1.shape", 3: "B1.shape"},
        "body_labels": {10: "A0", 11: "B0", 12: "A1", 13: "B1"},
        "shape_body": {0: 10, 1: 11, 2: 12, 3: 13},
        "shape_world": {0: 0, 1: 0, 2: 1, 3: 1},
        "body_world": {10: 0, 11: 0, 12: 1, 13: 1}})


def test_application_selects_one_world_from_mixed_captures(tmp_path):
    settings = cfg()
    settings.shape_members = {"A0.shape": "A", "B0.shape": "B",
                              "A1.shape": "A", "B1.shape": "B"}
    settings.body_members = {"A0": "A", "B0": "B", "A1": "A", "B1": "B"}
    saved = artifact(tmp_path, tuple(_mixed_capture(i) for i in range(3)),
                     settings)
    assert not hasattr(saved.batches[0], "world")
    objects = (member("A"), member("B"))
    for world in (0, 1):
        result, _ = apply_automatic_contact_window(
            observation(objects), saved, world=world)
        assert result.group_auto_measured
        assert len(result.group_holds) == 1
        assert result.group_holds[0].source == "automatic"


def test_world_without_acoustic_evidence_is_a_true_noop(tmp_path):
    objects = (member("A"), member("B"))
    telemetry = ContactRecord.sustained(
        0.0, 0.1, 10.0, port_a="A.face.p", port_b="B.face.p",
        source="telemetry")
    preload = MeasuredContactPreload(
        "A.face.p", "B.face.p", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0),
        (0.0, 0.0, -0.1), (0.0, 0.0, 0.0), 0.01, 0.0, 0.01,
        source="telemetry")
    original = replace(
        observation(objects), group_holds=(telemetry,),
        group_preloads=(preload,))
    result, diagnostics = apply_automatic_contact_window(
        original, artifact(tmp_path, static_captures()), world=9)
    assert result is original
    assert not result.group_auto_measured
    assert result.group_holds == (telemetry,)
    assert result.group_preloads == (preload,)
    assert diagnostics == {
        "authored_duplicates": [], "support_duplicates": [],
        "telemetry_replaced": 0, "automatic_holds": 0,
        "automatic_supports": 0,
    }


def test_rejected_event_is_not_silently_rendered(tmp_path):
    captures = list(static_captures())
    captures[2] = batch(3, (contact(),))
    objects = (member("A"), member("B"))
    with pytest.raises(ValueError, match="rejected event"):
        apply_automatic_contact_window(
            observation(objects, [event(2 * DT), event(3 * DT)]),
            artifact(tmp_path, captures))


@pytest.mark.parametrize("world_frame", (
    None,
    {"origin_world_m": (1.0, 2.0, 3.0)},
    {"origin_world_m": (1.0, 2.0, 3.0),
     "world_to_group_rotation": ((0, -1, 0), (1, 0, 0), (0, 0, 1))},
))
def test_acoustic_frame_round_trips_through_artifact(tmp_path, world_frame):
    settings = cfg()
    settings.world_frame = world_frame
    saved = artifact(tmp_path, static_captures(), settings)
    result, _ = apply_automatic_contact_window(
        observation((member("A"), member("B"))), saved)
    policy_frame = saved.manifest["policy"].group_frame
    if policy_frame is None:
        assert result.acoustic_frame is None
    else:
        expected = AcousticFrame.from_record(policy_frame)
        assert result.acoustic_frame == expected
    if world_frame and world_frame.get("world_to_group_rotation"):
        assert result.acoustic_frame.point((2, 2, 3)) == pytest.approx(
            (0, 1, 0))
        assert result.group_object_frames[0].objects[0].pose.position == (
            pytest.approx((2, -1, -3)))


def test_friction_start_does_not_enter_preload_event_times():
    source = SimpleNamespace(start_s=3 * DT)
    acoustics = SimpleNamespace(strikes=(event(2 * DT),))
    changes = {"friction_sources": (source,)}
    assert _event_times((event(DT),), acoustics) == [DT, 2 * DT]
    interior = SimpleNamespace(strikes=(event(2 * DT + 0.005),))
    assert _event_times((), interior) == [2 * DT + 0.005]
    assert changes["friction_sources"] == (source,)


def test_current_impact_does_not_replace_measured_event(tmp_path):
    from tests.sensors.audio.test_automatic_contact_v4_impacts import (
        capture, measured, run,
    )
    summary = measured(0b1111, impulse=0.002, speed=0.0)
    summary = replace(summary, friction_work_j=0.01, slip_distance_m=0.01,
                      slip_speed_m_s=0.01 / DT,
                      tangential_impulse_ns=(0.01, 0.0, 0.0))
    witness = run(summary, first=2, peak=0.0325, peak_index=3,
                  peak_force=13.0)
    captures = (capture(0, (summary, (witness,))),)
    original = observation((member("A"), member("B")), [event(0.005)])
    path = tmp_path / "current.sensetwin"
    save_automatic_contacts(cfg(), captures, path)
    result, diagnostics = apply_automatic_contact_window(
        original, load_automatic_contacts(path))
    assert len(result.events) == 1
    assert result.events[0].time_s == pytest.approx(0.005)
    assert result.events[0].contact.source == "authored"
    assert result.events[0].contact.impulse_ns is None
    assert diagnostics["replaced_events"] == []
    assert len(result.friction_sources) == 1
