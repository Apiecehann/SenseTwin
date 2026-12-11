"""Synthetic lifecycle, capture integrity and atomic-window tests for WP2."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_mapping import (
    ContactIdentityRegistry,
)
from sensetwin.sensors.audio.automatic_contact_model import FrameTransform
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredSupportPreload,
)
from sensetwin.sensors.audio.automatic_contact_timeline import (
    derive_automatic_contact_timeline,
)
from sensetwin.sensors.audio.newton_contact import GroupFrame
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, contact, objects, policy, pose, registry, support,
)


def _derive(captures, events=(), reg=None, settings=None):
    return derive_automatic_contact_timeline(
        objects(), captures, reg or registry(), events, settings or policy())


def _high(count, start=0):
    return [batch(index, (contact(),))
            for index in range(start, start + count)]


def test_hysteresis_release_closes_only_after_persistent_absence():
    captures = _high(2) + [batch(2), batch(3)]
    timeline = _derive(captures, events=(DT,),
                       settings=policy(release_duration_s=2 * DT))
    assert len(timeline.spans) == 1
    span = timeline.spans[0]
    assert span.start_s == pytest.approx(DT)
    assert span.end_s == pytest.approx(3 * DT)
    assert span.mean_force_n == pytest.approx(10)
    assert len(timeline.preload_windows) == 1


def test_present_low_force_release_uses_release_duration():
    low = contact(force=(0, 0, -0.5))
    captures = _high(2) + [batch(2, (low,)), batch(3, (low,)), batch(4)]
    settings = policy(release_duration_s=2 * DT)
    span = _derive(captures, settings=settings).spans[0]
    assert span.end_s == pytest.approx(3 * DT)


def test_tangential_member_motion_does_not_block_promotion():
    moving = contact(midpoint=(0.02, 0, 0))
    captures = [batch(0, (contact(),)), batch(1, (moving,), a=(0.02, 0, 0)),
                batch(2, (moving,), a=(0.02, 0, 0))]
    span = _derive(captures, settings=policy(capture_radius_m=0.03)).spans[0]
    assert span.start_s == pytest.approx(DT)


def test_relative_normal_port_speed_must_persist_before_promotion():
    moving = contact(midpoint=(0, 0, 0.01))
    captures = [batch(0, (contact(),)), batch(1, (moving,), a=(0, 0, 0.02)),
                batch(2, (moving,), a=(0, 0, 0.02)),
                batch(3, (moving,), a=(0, 0, 0.02)),
                batch(4, (moving,), a=(0, 0, 0.02))]
    span = _derive(captures, settings=policy(capture_radius_m=0.03)).spans[0]
    assert span.start_s == pytest.approx(3 * DT)


@pytest.mark.parametrize("change", [
    {"sample_index": 2}, {"sequence": 2}, {"time_s": 3 * DT},
])
def test_capture_discontinuity_is_unknown_not_release(change):
    captures = _high(2) + [batch(3, (contact(),), **change)]
    events = (2 * DT, 3 * DT)
    timeline = _derive(captures, events=events)
    assert len(timeline.spans) == 1
    assert timeline.spans[0].end_s == pytest.approx(3 * DT)
    assert timeline.diagnostics.capture_gaps == ((DT, 3 * DT),)
    assert timeline.diagnostics.rejected_events == (2 * DT,)
    assert len(timeline.preload_windows) == 1
    assert timeline.preload_windows[0].event_time_s == pytest.approx(3 * DT)


def test_preload_window_cannot_bridge_a_sequence_gap():
    captures = _high(2) + [batch(3, (contact(),))]
    settings = policy(preload_window_s=2 * DT)
    timeline = _derive(captures, events=(3 * DT,), settings=settings)
    assert timeline.diagnostics.rejected_events == (3 * DT,)
    assert not timeline.preload_windows


def test_substep_capture_sequence_jumps_are_contiguous_control_steps():
    captures = [batch(index, (contact(),), sequence=index * 200)
                for index in range(3)]
    timeline = _derive(captures, events=(2 * DT,),
                       settings=policy(preload_window_s=2 * DT))
    assert not timeline.diagnostics.capture_gaps
    assert len(timeline.preload_windows) == 1


def test_known_absence_resets_candidate_duration():
    captures = [batch(0, (contact(),)), batch(1),
                batch(2, (contact(),)), batch(3, (contact(),)),
                batch(4, (contact(),))]
    span = _derive(captures).spans[0]
    assert span.start_s == pytest.approx(3 * DT)


def test_capture_gap_resets_candidate_duration():
    captures = [batch(0, (contact(),)), batch(2, (contact(),)),
                batch(3, (contact(),)), batch(4, (contact(),)),
                batch(5, (contact(),))]
    span = _derive(captures).spans[0]
    assert span.start_s == pytest.approx(4 * DT)


def test_left_and_right_censoring_are_diagnosed():
    timeline = _derive(_high(3))
    assert timeline.diagnostics.censored_start
    assert timeline.diagnostics.censored_end


def test_empty_capture_is_valid_and_has_no_contacts():
    timeline = _derive([batch(0), batch(1)], events=(DT,))
    assert not timeline.spans
    assert not timeline.preload_windows
    assert not timeline.diagnostics.censored_start
    assert not timeline.diagnostics.censored_end


def test_multiworld_contacts_and_poses_are_isolated():
    foreign_values = dict(vars(contact(body0=20, body1=21,
                                      midpoint=(2, 0, 0),
                                      force=(0, 0, -20))), world=1)
    foreign = SimpleNamespace(**foreign_values)
    captures = []
    for index in range(3):
        item = batch(index, (contact(midpoint=(1, 0, 0)), foreign),
                     a=(1, 0, 0), b=(1, 0, 0))
        item.contact_body_poses += (pose(20, (2, 0, 0)), pose(21, (2, 0, 0)))
        item.event_body_poses += (pose(20, (2, 0, 0)), pose(21, (2, 0, 0)))
        worlds = [0] * 22
        worlds[20] = worlds[21] = 1
        item.body_world = tuple(worlds)
        captures.append(item)
    base = registry()
    reg = ContactIdentityRegistry(
        base.shape_members, {**base.body_members, 20: "A", 21: "B"},
        base.external_shapes, base.ignored_shapes, base.external_radii_m,
        base.body_to_member)
    for world, force, position in ((0, 10, 1), (1, 20, 2)):
        timeline = derive_automatic_contact_timeline(
            objects(), captures, reg, (2 * DT,), policy(), world=world)
        assert timeline.spans[0].mean_force_n == pytest.approx(force)
        assert all(item.position_m == pytest.approx((position, 0, 0))
                   for item in timeline.member_poses)


def test_empty_filtered_world_preserves_capture_cadence():
    timeline = derive_automatic_contact_timeline(
        objects(), _high(3), registry(), (), policy(), world=9)
    assert not timeline.spans
    assert not timeline.diagnostics.capture_gaps


def test_preload_window_rounds_up_to_whole_control_samples():
    dt = 1.0 / 30.0
    captures = [batch(index, (contact(),), time_s=(index + 1) * dt,
                      duration=dt) for index in range(2)]
    settings = policy(min_duration_s=dt, preload_window_s=0.02)
    timeline = _derive(captures, events=(dt,), settings=settings)
    window = timeline.preload_windows[0]
    assert window.end_s - window.start_s == pytest.approx(dt)
    assert window.preloads[0].duration_s == pytest.approx(dt)


def test_transient_collision_never_becomes_hold_or_preload():
    timeline = _derive(_high(1), events=(0,))
    assert not timeline.spans
    assert not timeline.preload_windows


def _two_port_objects():
    ports = tuple(SimpleNamespace(id=f"p{index}", kind="area",
                                  position=(index, 0, 0), normal=(0, 0, -1),
                                  radius_m=0.01) for index in range(2))
    element = SimpleNamespace(id="face", ports=ports)
    refs = tuple(f"face.{port.id}" for port in ports)
    spec = SimpleNamespace(elements=(element,), support_ports=refs)
    pose = SimpleNamespace(apply=lambda value: value,
                           apply_normal=lambda value: value)
    return tuple(SimpleNamespace(id=member, pose=pose, spec=spec)
                 for member in ("A", "B"))


def test_one_atomic_window_integrates_all_control_samples():
    captures = []
    for index, loads in enumerate(((10, 20), (30, 40), (50, 60))):
        samples = tuple(contact(midpoint=(port, 0, 0),
                                force=(0, 0, -load))
                        for port, load in enumerate(loads))
        captures.append(batch(index, samples, time_s=(index + 1) * DT))
    settings = policy(preload_window_s=2 * DT)
    timeline = derive_automatic_contact_timeline(
        _two_port_objects(), captures, registry(), (3 * DT,), settings)
    assert len(timeline.preload_windows) == 1
    window = timeline.preload_windows[0]
    assert window.start_s == pytest.approx(DT)
    assert window.end_s == pytest.approx(3 * DT)
    assert len(window.preloads) == 2
    assert [load.normal_force_n for load in window.preloads] == pytest.approx(
        [40, 50])
    assert all(load.window_start_s == window.start_s
               for load in window.preloads)
    assert all(load.window_end_s == window.end_s for load in window.preloads)


def test_active_set_change_rejects_the_whole_atomic_window():
    first = contact()
    second = contact(midpoint=(1, 0, 0), force=(0, 0, -20))
    captures = _high(2) + [
        batch(2, (first, second)), batch(3, (first, second))]
    timeline = derive_automatic_contact_timeline(
        _two_port_objects(), captures, registry(), (2 * DT, 3 * DT), policy())
    assert timeline.diagnostics.rejected_events == (2 * DT,)
    assert len(timeline.preload_windows) == 1
    assert len(timeline.preload_windows[0].preloads) == 2


def test_external_support_preload_uses_member_wrench_and_series_radius():
    captures = [batch(index, (support(),)) for index in range(3)]
    timeline = _derive(captures, events=(2 * DT,), reg=registry(external=True))
    window = timeline.preload_windows[0]
    assert not window.preloads
    assert len(window.supports) == 1
    load = window.supports[0]
    assert load.normal_force_n == pytest.approx(10)
    assert load.force_n == pytest.approx((0, 0, -10))
    assert load.torque_nm == pytest.approx((0, 0, 0))
    assert timeline.spans[0].radius_m == pytest.approx(1 / (100 + 2))


def test_preload_position_uses_event_pose_without_readding_torque_lever():
    captures = [batch(index, (contact(),)) for index in range(2)]
    event = contact(midpoint=(1, 0, 0), torque=(0, 1, 0))
    captures.append(batch(2, (event,), a=(1, 0, 0), b=(1, 0, 0)))
    timeline = _derive(captures, events=(2 * DT,))
    load = timeline.preload_windows[0].preloads[0]
    assert load.position_m == pytest.approx((1, 0, 0))
    assert load.torque_nm == pytest.approx((0, -11, 0))


def test_zero_length_automatic_span_is_rejected():
    from dataclasses import replace
    from sensetwin.sensors.audio.automatic_contact_model import (
        AutomaticContactSpan,
    )
    span = AutomaticContactSpan(
        "hold", "A.face.p", "B.face.p", 1, 2, (0, 0, 1), 10, 0.01)
    with pytest.raises(ValueError, match="follow"):
        replace(span, end_s=span.start_s)


def test_support_preload_validation_and_properties():
    load = MeasuredSupportPreload(
        "A.face.p", (0, 0, 0), (0, 0, -1), (0, 0, -20), (1, 0, 0),
        2.0, 1.0, 3.0)
    assert load.force_n == pytest.approx((0, 0, -10))
    assert load.torque_nm == pytest.approx((0.5, 0, 0))
    assert load.normal_force_n == pytest.approx(10)
    assert load.friction_force_n == pytest.approx((0, 0, 0))
    with pytest.raises(ValueError, match="duration"):
        MeasuredSupportPreload(
            "A.face.p", (0, 0, 0), (0, 0, -1), (0, 0, -20), (0, 0, 0),
            1.0, 1.0, 3.0)


def test_event_pose_rotation_composes_group_and_member_frames():
    root = 2 ** -0.5
    frame = GroupFrame((0, 0, 0), ((0, -1, 0), (1, 0, 0), (0, 0, 1)))
    reg = registry(transforms={
        "A": FrameTransform((1, 0, 0), (0, 0, root, root)),
        "B": FrameTransform()})
    event = SimpleNamespace(body_id=10, position_world_m=(0, 0, 0),
                            quaternion_world_xyzw=(0, 0, root, root))
    other = SimpleNamespace(body_id=11, position_world_m=(0, 0, 0),
                            quaternion_world_xyzw=(0, 0, 0, 1))
    capture = batch(0, event_poses=(event, other))
    timeline = _derive([capture], events=(0,), reg=reg,
                       settings=policy(group_frame=frame))
    pose = next(item for item in timeline.member_poses
                if item.member_id == "A")
    assert pose.position_m == pytest.approx((-1, 0, 0))
    assert pose.quaternion_xyzw == pytest.approx((0, 0, -root, root))
