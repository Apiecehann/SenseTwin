"""Offline application, event poses and authored/telemetry precedence tests."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.sensors.audio.automatic_contact_apply import (
    _authored_holds, _authored_supports,
)
from sensetwin.sensors.audio.automatic_contact_apply_window import (
    _event_times, apply_automatic_contact_window,
)
from sensetwin.sensors.audio.automatic_contact_io import (
    save_automatic_contacts,
)
from tests.sensors.audio.automatic_contact_reader_fixtures import (
    load_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_model import (
    AutomaticMemberPose,
)
from sensetwin.sensors.audio.automatic_contact_poses import event_frames
from sensetwin.sensors.audio.pbr_engine.core.acoustic_frame import (
    AcousticFrame,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord, LoadInterval,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    ExternalSupportRecord, GroupObject, ObjectPose,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, ElementSpec, JunctionSpec, PortSpec,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, contact, pose, support,
)


def cfg(external=False):
    transforms = {member: {"position_m": [0.0, 0.0, 0.0],
                           "quaternion_world_xyzw": [0.0, 0.0, 0.0, 1.0]}
                  for member in ("A", "B")}
    values = dict(
        shape_members={"A.shape": "A", "B.shape": "B"},
        body_members={"A": "A", "B": "B"},
        body_to_member=transforms,
        establish_force_n=5.0, release_force_n=1.0,
        establish_speed_m_s=1.0, min_duration_s=2 * DT,
        release_duration_s=DT, capture_radius_m=0.001,
        preload_window_s=DT)
    if external:
        values.update(shape_members={"A.shape": "A"},
                      body_members={"A": "A"},
                      body_to_member={"A": transforms["A"]},
                      external_shapes=("ground",),
                      external_radii_m={"ground": 0.5})
    return AutomaticContactCfg(**values)


def member(name):
    port = PortSpec("p", "point", radius_m=0.01)
    element = ElementSpec("face", "solid", "hardwood", (0.1, 0.1, 0.1),
                          ports=(port,))
    scene = AssemblySpec((element,), (), contact_ports=("face.p",),
                         support_ports=("face.p",))
    return GroupObject(name, scene, mass_kg=0.2)


def event(time_s=2 * DT):
    strike = ContactRecord(time_s, "A.face.p", "B.face.p", (0, 0, -1))
    return DiscreteStrikeEvent(time_s, 1.0, contact=strike)


def observation(objects, events=None):
    return CausalSceneObservation(
        "group_impact", 0.1, 4800, 0, contact_mu=0.35,
        events=list(events or [event()]), group_objects=tuple(objects))


def artifact(tmp_path, captures, settings=None):
    settings = settings or cfg()
    path = tmp_path / "automatic.sensetwin"
    save_automatic_contacts(settings, captures, path)
    return load_automatic_contacts(path)


def static_captures():
    return tuple(batch(index, (contact(),)) for index in range(3))


def test_static_contact_application_preserves_base_objects(tmp_path):
    objects = (member("A"), member("B"))
    obs = observation(objects)
    result, diagnostics = apply_automatic_contact_window(
        obs, artifact(tmp_path, static_captures()))
    assert result.group_objects is obs.group_objects
    assert result.group_auto_measured
    hold = result.group_holds[0]
    assert hold.source == "automatic"
    assert hold.kind == "hold"
    assert (hold.port_a, hold.port_b) == ("A.face.p", "B.face.p")
    assert hold.intervals[0].duration_s == pytest.approx(2 * DT - hold.time_s)
    assert hold.intervals[0].force_n == pytest.approx(10.0)
    assert len(result.group_preloads) == 1
    assert result.group_object_frames[0].time_s == 2 * DT
    assert diagnostics["automatic_holds"] == 1


def test_moving_event_poses_become_rotation_matrices(tmp_path):
    captures = list(static_captures())
    captures[-1] = batch(2, (contact(),), event_poses=(
        pose(10, (0.1, 0.2, 0.3), (0.5, 0.5, 0.5, 0.5)),
        pose(11, (0.2, 0.1, 0.0), (0, 0, 0, 1))))
    result, _ = apply_automatic_contact_window(
        observation((member("A"), member("B"))),
        artifact(tmp_path, captures))
    frame = result.group_object_frames[0]
    assert frame.objects[0].pose.position == (0.1, 0.2, 0.3)
    assert frame.objects[0].pose.rotation[0] == pytest.approx((0, 0, 1))
    assert frame.objects[0].pose.rotation[1] == pytest.approx((1, 0, 0))
    assert frame.objects[0].pose.rotation[2] == pytest.approx((0, 1, 0))
    assert result.group_objects[0].pose == ObjectPose()


def test_event_time_alias_does_not_duplicate_float_neighbor_frame():
    sampled = 0.13333333333333333
    physical = 0.13333333333333336
    poses = tuple(
        AutomaticMemberPose(sampled, name, (0.0, 0.0, 0.0), (0, 0, 0, 1))
        for name in ("A", "B")
    )
    frames = event_frames(
        (member("A"), member("B")), poses, {physical: sampled}
    )
    assert len(frames) == 1
    assert frames[0].time_s == sampled


def _authored(result, **changes):
    hold = result.group_holds[0]
    values = dict(time_s=hold.time_s, port_a=hold.port_a, port_b=hold.port_b,
                  normal=hold.normal, source="authored")
    values.update(changes)
    return ContactRecord.sustained(
        values.pop("time_s"), hold.intervals[0].duration_s, 10.0, **values)


def test_exact_authored_duplicate_wins_with_diagnostic(tmp_path):
    objects = (member("A"), member("B"))
    first, _ = apply_automatic_contact_window(
        observation(objects), artifact(tmp_path, static_captures()))
    result, diagnostics = apply_automatic_contact_window(
        replace(observation(objects), group_holds=(_authored(first),)),
        artifact(tmp_path, static_captures()))
    assert len(result.group_holds) == 1
    assert result.group_holds[0].source == "authored"
    assert diagnostics["authored_duplicates"] == [("A.face.p", "B.face.p")]


def test_conflicting_authored_normal_is_an_error(tmp_path):
    objects = (member("A"), member("B"))
    first, _ = apply_automatic_contact_window(
        observation(objects), artifact(tmp_path, static_captures()))
    conflict = _authored(first, normal=(0, 0, -1))
    with pytest.raises(ValueError, match="conflict"):
        apply_automatic_contact_window(
            replace(observation(objects), group_holds=(conflict,)),
            artifact(tmp_path, static_captures()))


def test_contact_source_must_be_nonempty_string():
    with pytest.raises(ValueError, match="source"):
        ContactRecord(0.0, source=" ")


def test_telemetry_holds_are_replaced(tmp_path):
    objects = (member("A"), member("B"))
    result, diagnostics = apply_automatic_contact_window(
        observation(objects), artifact(tmp_path, static_captures()))
    telemetry = _authored(result, source="telemetry")
    applied, diagnostics = apply_automatic_contact_window(
        replace(observation(objects), group_holds=(telemetry,)),
        artifact(tmp_path, static_captures()))
    assert all(hold.source == "automatic" for hold in applied.group_holds)
    assert diagnostics["telemetry_replaced"] == 1


def test_hold_matching_visits_only_overlapping_candidates(monkeypatch):
    from sensetwin.sensors.audio import automatic_contact_apply as apply

    automatic = tuple(ContactRecord.sustained(
        index * 2.0, 1.0, 10.0, port_a="A.p", port_b="B.p",
        normal=(0, 0, -1), source="automatic") for index in range(1000))
    authored = tuple(ContactRecord.sustained(
        index * 2.0, 1.0, 10.0, port_a="A.p", port_b="B.p",
        normal=(0, 0, -1)) for index in range(1000))
    calls = []
    original = apply._duplicate

    def counted(first, second):
        calls.append((first.time_s, second.time_s))
        return original(first, second)

    monkeypatch.setattr(apply, "_duplicate", counted)
    diagnostics = {"authored_duplicates": [], "telemetry_replaced": 0}
    result = _authored_holds(authored, automatic, diagnostics)
    assert len(result) == 1000
    assert len(calls) == 1000


def test_support_conflicts_use_a_port_index(monkeypatch):
    from sensetwin.sensors.audio import automatic_contact_apply as apply

    existing = tuple(SimpleNamespace(port=f"A.p{index}")
                     for index in range(1000))
    automatic = tuple(SimpleNamespace(port=f"B.p{index}")
                      for index in range(1000))
    calls = []
    original = apply._check_support_conflict

    def indexed(ports, support):
        assert isinstance(ports, set)
        calls.append(support.port)
        original(ports, support)

    monkeypatch.setattr(apply, "_check_support_conflict", indexed)
    diagnostics = {"support_duplicates": []}
    result = _authored_supports((), existing, automatic, diagnostics)
    assert len(result) == 2000
    assert len(calls) == 1000


def test_external_support_and_authored_junction_duplicate(tmp_path):
    objects = (member("A"),)
    captures = tuple(batch(index, (support(),)) for index in range(3))
    obs = observation(objects)
    result, diagnostics = apply_automatic_contact_window(
        obs, artifact(tmp_path, captures, cfg(external=True)))
    assert len(result.group_supports) == 1
    assert isinstance(result.group_supports[0], ExternalSupportRecord)
    assert len(result.group_support_preloads) == 1
    with pytest.raises(ValueError, match="support conflict"):
        apply_automatic_contact_window(
            replace(obs, group_supports=result.group_supports),
            artifact(tmp_path, captures, cfg(external=True)))
    junction = JunctionSpec("fix", "glue", ("face.p", "Fixed.fix"))
    spec = replace(objects[0].spec, junctions=(junction,))
    hardcoded = replace(objects[0], spec=spec)
    result, diagnostics = apply_automatic_contact_window(
        observation((hardcoded,)),
        artifact(tmp_path, captures, cfg(external=True)))
    assert result.group_supports == ()
    assert result.group_support_preloads == ()
    assert diagnostics["support_duplicates"] == ["A.face.p"]
