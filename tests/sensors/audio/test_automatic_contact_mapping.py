"""Synthetic mapping, signs, aggregation and frame tests for WP2."""
from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio import automatic_contact_mapping as mapping
from sensetwin.sensors.audio.automatic_contact_mapping import (
    ContactIdentityRegistry, Port, authored_ports, capture_evidence,
)
from sensetwin.sensors.audio.automatic_contact_model import FrameTransform
from sensetwin.sensors.audio.automatic_contact_timeline import (
    derive_automatic_contact_timeline,
)
from sensetwin.sensors.audio.newton_contact import GroupFrame
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, contact, objects, policy, pose, registry, support,
)


def _derive(captures, reg=None, settings=None, events=()):
    return derive_automatic_contact_timeline(
        objects(), captures, reg or registry(), events, settings or policy())


def test_shape_reversal_negates_the_whole_wrench_together():
    first = contact(midpoint=(0.0005, 0, 0), torque=(0, 1, 0))
    forward = capture_evidence(batch(0, (first,)), registry(),
                               authored_ports(objects(), policy()), policy())
    values = dict(vars(first), shape0=1, shape1=0, body0=11, body1=10,
                  normal_a_to_b=(0, 0, -1), force_on_body0_world_n=(0, 0, 10),
                  torque_on_body0_contact_nm=(0, -1, 0))
    backward = capture_evidence(
        batch(0, (SimpleNamespace(**values),)), registry(),
        authored_ports(objects(), policy()), policy())
    left, right = forward.contacts[0], backward.contacts[0]
    assert left.key == right.key
    reversed_raw = SimpleNamespace(**values)
    assert reversed_raw.force_on_body0_world_n == pytest.approx(
        tuple(-item for item in first.force_on_body0_world_n))
    assert reversed_raw.torque_on_body0_contact_nm == pytest.approx(
        tuple(-item for item in first.torque_on_body0_contact_nm))
    assert right.force == pytest.approx(left.force)
    assert right.torque == pytest.approx(left.torque)


def test_manifold_points_sum_before_threshold_and_survive_churn():
    points = (contact(force=(0, 0, -3)), contact(force=(0, 0, -3)))
    captures = [batch(0, points), batch(1, (contact(force=(0, 0, -6)),)),
                batch(2, (contact(force=(0, 0, -6)),))]
    timeline = _derive(captures, events=(2 * DT,))
    assert len(timeline.spans) == 1
    assert timeline.spans[0].mean_force_n == pytest.approx(6)
    window = timeline.preload_windows[0]
    assert window.preloads[0].force_n == pytest.approx((0, 0, 6))
    assert window.preloads[0].torque_nm == pytest.approx((0, 0, 0))


def test_ambiguous_port_mapping_is_an_error():
    port = SimpleNamespace(id="q", kind="point", position=(0, 0, 0),
                           normal=(0, 0, -1), radius_m=0.01)
    with pytest.raises(ValueError, match="2 support-port pairs"):
        derive_automatic_contact_timeline(
            objects((port,)), [batch(0, (contact(),))], registry(),
            (), policy())


def _grid_ports():
    return tuple(
        Port(f"{member}{index}", member, (x, 0, 0), (0, 0, -1), 0.01,
             (x, 0, 0), (0, 0, -1))
        for member in ("A", "B") for index, x in enumerate((0, 0.02)))


@pytest.mark.parametrize("external", (False, True))
def test_normal_drift_within_policy_is_accepted(external):
    angle = math.radians(8)
    normal = (math.sin(angle), 0, math.cos(angle))
    sample = support(normal=normal) if external else contact(normal=normal)
    evidence = capture_evidence(
        batch(0, (sample,)), registry(external=external),
        authored_ports(objects(), policy()),
        policy(graph_normal_drift_deg=9))
    assert len(evidence.contacts) == 1


@pytest.mark.parametrize("external", (False, True))
def test_normal_drift_beyond_policy_is_rejected(external):
    angle = math.radians(10)
    normal = (math.sin(angle), 0, math.cos(angle))
    sample = support(normal=normal) if external else contact(normal=normal)
    with pytest.raises(ValueError, match="maps to 0"):
        capture_evidence(
            batch(0, (sample,)), registry(external=external),
            authored_ports(objects(), policy()),
            policy(graph_normal_drift_deg=9))


@pytest.mark.parametrize("external", (False, True))
def test_nearest_compatible_port_is_selected(external):
    sample = support(midpoint=(0.008, 0, 0)) if external else contact(
        midpoint=(0.008, 0, 0))
    evidence = capture_evidence(
        batch(0, (sample,)), registry(external=external), _grid_ports(),
        policy(capture_radius_m=0.021))
    assert evidence.contacts[0].port_a.name == "A0"
    assert evidence.contacts[0].key[2] == ("" if external else "B0")


@pytest.mark.parametrize("external,count,description", (
    (False, 4, "support-port pairs"), (True, 2, "acoustic ports")))
def test_equal_summed_distance_ties_are_rejected(external, count, description):
    sample = support(midpoint=(0.01, 0, 0)) if external else contact(
        midpoint=(0.01, 0, 0))
    with pytest.raises(
            ValueError, match=f"{count} {description}.*equal summed distance"):
        capture_evidence(
            batch(0, (sample,)), registry(external=external), _grid_ports(),
            policy(capture_radius_m=0.021))


@pytest.mark.parametrize("external,per_contact", ((False, 4), (True, 2)))
def test_matching_scores_each_port_once_and_cosines_once_per_capture(
        monkeypatch, external, per_contact):
    distances, cosines = [], []
    distance, cosine = mapping.math.dist, mapping.math.cos

    def counted_distance(first, second):
        distances.append((first, second))
        return distance(first, second)

    def counted_cosine(value):
        cosines.append(value)
        return cosine(value)

    monkeypatch.setattr(mapping.math, "dist", counted_distance)
    monkeypatch.setattr(mapping.math, "cos", counted_cosine)
    sample = support(midpoint=(0.008, 0, 0)) if external else contact(
        midpoint=(0.008, 0, 0))
    capture_evidence(
        batch(0, (sample, sample)), registry(external=external), _grid_ports(),
        policy(capture_radius_m=0.021))
    assert len(distances) == 2 * per_contact
    assert len(cosines) == 1


def test_member_port_index_preserves_authored_order():
    ports = tuple(SimpleNamespace(member_id=member)
                  for member in ("B", "A", "B"))
    indexed = mapping._index_ports(ports)
    assert indexed == {"B": (ports[0], ports[2]), "A": (ports[1],)}


@pytest.mark.parametrize("external,count,description", (
    (False, 2, "support-port pairs"), (True, 2, "acoustic ports")))
def test_tie_count_only_includes_nearest_compatible_matches(
        external, count, description):
    positions = {"A": (0, 0.004, 1), "B": (0, 1)}
    ports = tuple(
        Port(f"{member}{index}", member, (x, 0, 0), (0, 0, -1), 0.01,
             (x, 0, 0), (0, 0, -1))
        for member, values in positions.items()
        for index, x in enumerate(values))
    sample = support(midpoint=(0.002, 0, 0)) if external else contact(
        midpoint=(0.002, 0, 0))
    with pytest.raises(
            ValueError, match=f"{count} {description}.*equal summed distance"):
        capture_evidence(
            batch(0, (sample,)), registry(external=external), ports,
            policy(capture_radius_m=0.01))


def test_line_and_ring_automatic_mapping_is_explicitly_unsupported():
    port = SimpleNamespace(id="p", kind="ring", position=(0, 0, 0),
                           normal=(0, 0, -1), radius_m=0.01)
    element = SimpleNamespace(id="face", ports=(port,))
    spec = SimpleNamespace(elements=(element,), support_ports=("face.p",))
    pose = SimpleNamespace(apply=lambda value: value,
                           apply_normal=lambda value: value)
    members = tuple(SimpleNamespace(id=name, pose=pose, spec=spec)
                    for name in ("A", "B"))
    with pytest.raises(ValueError, match="line/ring"):
        derive_automatic_contact_timeline(
            members, [batch(0, (contact(),))], registry(), (), policy())


def test_inactive_zero_force_contact_needs_no_port_match():
    inactive = contact(force=(0, 0, 0), midpoint=(1, 0, 0),
                       normal=(1, 0, 0))
    timeline = _derive([batch(0, (inactive,))])
    assert not timeline.spans
    assert not timeline.preload_windows


def test_zero_port_matches_is_an_error():
    with pytest.raises(ValueError, match="0 support-port pairs"):
        _derive([batch(0, (contact(midpoint=(1, 0, 0)),))])


def test_unresolved_shapes_are_diagnosed_and_reject_events():
    unknown = contact(shape1=99, body1=100)
    timeline = _derive([batch(0, (contact(),)), batch(1, (contact(),)),
                        batch(2, (unknown,)), batch(3)], events=(2 * DT,))
    assert timeline.diagnostics.unresolved_shapes == (99,)
    assert timeline.diagnostics.rejected_events == (2 * DT,)
    assert not timeline.preload_windows


def test_ground_and_self_contacts_are_ignored():
    ignored = contact(shape1=3, body1=-1)
    captures = [batch(0, (ignored, contact(shape1=0, body1=10)))]
    timeline = _derive(captures, events=(0,))
    assert not timeline.spans
    assert not timeline.preload_windows
    assert timeline.diagnostics.ignored_contacts


def test_static_global_minus_one_is_preserved():
    reg = registry(external=True)
    timeline = _derive([batch(index, (support(),)) for index in range(3)],
                       reg, events=(2 * DT,))
    assert len(timeline.spans) == 1
    assert timeline.spans[0].kind == "support"
    assert all(pose.member_id != "-1" for pose in timeline.member_poses)


def test_external_support_signs_and_series_radius_are_order_independent():
    forward = support()
    values = dict(vars(forward), shape0=2, shape1=0, body0=-1, body1=10,
                  normal_a_to_b=(0, 0, -1), force_on_body0_world_n=(0, 0, 10))
    backward = SimpleNamespace(**values)
    reg = registry(external=True)
    left = _derive([batch(0, (forward,))], reg)
    right = _derive([batch(0, (backward,))], reg)
    assert not left.spans and not right.spans
    first = capture_evidence(batch(0, (forward,)), reg,
                             authored_ports(objects(), policy()), policy())
    second = capture_evidence(batch(0, (backward,)), reg,
                              authored_ports(objects(), policy()), policy())
    assert first.contacts[0].force == pytest.approx((0, 0, -10))
    assert second.contacts[0].force == pytest.approx((0, 0, -10))
    assert first.contacts[0].radius == pytest.approx(1 / (100 + 2))


def test_same_member_different_shapes_are_diagnosed_ignored():
    base = registry()
    reg = ContactIdentityRegistry(
        {**base.shape_members, 4: "A"}, base.body_members,
        base.external_shapes,
        base.ignored_shapes, base.external_radii_m, base.body_to_member)
    sample = contact(shape1=4, body1=10)
    timeline = _derive([batch(index, (sample,)) for index in range(3)], reg)
    assert timeline.diagnostics.ignored_contacts == ((0, 4),)
    assert not timeline.spans


def test_scripted_external_body_is_an_accepted_support():
    sample = support(body1=20)
    reg = registry(external=True)
    timeline = _derive([batch(index, (sample,)) for index in range(3)],
                       reg, events=(2 * DT,))
    assert len(timeline.spans) == 1
    assert not timeline.diagnostics.unsupported_contacts


def test_flat_side_uses_other_radius_and_two_flat_sides_fail():
    from sensetwin.sensors.audio.automatic_contact_mapping import (
        _series_radius,
    )
    assert _series_radius(None, 0.5) == pytest.approx(0.5)
    assert _series_radius(0.5, None) == pytest.approx(0.5)
    assert _series_radius(0.01, 0.5) == pytest.approx(1 / (100 + 2))
    with pytest.raises(ValueError, match="positive curvature"):
        _series_radius(None, None)


def test_registry_requires_exact_acoustic_member_transform_set():
    base = registry()
    transforms = {"A": base.body_to_member["A"]}
    with pytest.raises(ValueError, match="exactly"):
        ContactIdentityRegistry(
            base.shape_members, base.body_members, base.external_shapes,
            base.ignored_shapes, base.external_radii_m, transforms)


def test_tensile_or_wrong_body_reaction_is_not_absed_away():
    with pytest.raises(ValueError, match="tensile"):
        _derive([batch(0, (contact(force=(0, 0, 10)),))])


def test_contact_ports_follow_snapshot_body_pose_and_member_transform():
    transforms = {"A": FrameTransform((-1, 0, 0), (0, 0, 0, 1)),
                  "B": FrameTransform((-1, 0, 0), (0, 0, 0, 1))}
    reg = registry(transforms=transforms)
    captures = [batch(index, (contact(midpoint=(-1, 0, 0)),))
                for index in range(3)]
    timeline = _derive(captures, reg)
    assert len(timeline.spans) == 1
    assert timeline.spans[0].start_s == pytest.approx(DT)


def test_event_pose_uses_body_to_member_and_group_frame():
    transforms = {"A": FrameTransform((1, 0, 0), (0, 0, 0, 1)),
                  "B": FrameTransform()}
    frame = GroupFrame((0.5, 0, 0))
    reg = registry(transforms=transforms)
    event = (batch(0, event_poses=(
        SimpleNamespace(body_id=10, position_world_m=(0, 0, 0),
                        quaternion_world_xyzw=(0, 0, 0, 1)),
        SimpleNamespace(body_id=11, position_world_m=(0, 0, 0),
                        quaternion_world_xyzw=(0, 0, 0, 1)))),)
    timeline = _derive(event, reg, policy(group_frame=frame), events=(0,))
    member_a = next(pose for pose in timeline.member_poses
                    if pose.member_id == "A")
    assert member_a.position_m == pytest.approx((0.5, 0, 0))


def test_external_only_contacts_need_no_acoustic_member_poses():
    base = registry()
    reg = ContactIdentityRegistry(
        base.shape_members, base.body_members, frozenset({2, 3}),
        frozenset(), {2: 0.5, 3: 0.5}, base.body_to_member)
    external = contact(shape0=2, shape1=3, body0=-1, body1=-1)
    capture = batch(0, (external,), event_poses=(pose(-1),))
    capture.contact_body_poses = (pose(-1),)
    evidence = capture_evidence(
        capture, reg, authored_ports(objects(), policy()), policy())
    assert not evidence.contacts
    assert evidence.member_positions == {}


def test_nonparticipating_member_pose_is_not_required():
    reg = registry(external=True)
    capture = batch(0, (support(),), event_poses=(pose(10), pose(-1)))
    capture.contact_body_poses = (pose(10), pose(-1))
    evidence = capture_evidence(
        capture, reg, authored_ports(objects(), policy()), policy())
    assert set(evidence.member_positions) == {"A"}
    assert evidence.contacts[0].port_a.member_id == "A"


def test_participating_member_pose_is_still_required():
    capture = batch(0, (contact(),))
    capture.contact_body_poses = (pose(11), pose(-1))
    with pytest.raises(ValueError, match="no contact body pose"):
        capture_evidence(
            capture, registry(), authored_ports(objects(), policy()), policy())


def test_torque_origin_uses_midpoint_not_stable_port_position():
    sample = contact(midpoint=(1.1, 0, 0), torque=(0, 1, 0))
    captures = [batch(0, (sample,)), batch(1, (sample,))]
    settings = policy(capture_radius_m=1.2)
    timeline = _derive(captures, settings=settings, events=(DT,))
    load = timeline.preload_windows[0].preloads[0]
    assert load.position_m == pytest.approx((0, 0, 0))
    assert load.torque_nm == pytest.approx((0, -12, 0))


def test_contact_speed_uses_measured_body_twist_when_poses_are_static():
    from sensetwin.sensors.audio.automatic_contact_motion import (
        MemberMotion, MotionRecord,
    )

    motion = MotionRecord(0.01, "simulator_body_state", tuple(
        MemberMotion(member, (0, 0, speed), (0, 0, speed),
                     (0, 0, 0), (0, 0, 0), 0.0, 0.0, 0.01,
                     "simulator_body_state")
        for member, speed in (("A", 0.0), ("B", 2.0))))
    capture = batch(0, (contact(),))
    capture.member_motion = motion
    evidence = capture_evidence(
        capture, registry(), authored_ports(objects(), policy()), policy())
    assert evidence.contacts[0].speed_m_s == pytest.approx(2.0)


def test_eccentric_port_torque_matches_analytic_shift():
    torque = mapping._port_torque(
        (1.1, 0, 0), (0.2, 0, 0), (0, 0, -10), (0, 1, 0), 1,
        GroupFrame())
    assert torque == pytest.approx((0, 10, 0))


def test_timeline_uses_geometry_derived_capture_radius():
    from types import SimpleNamespace

    extra = SimpleNamespace(id="q", kind="point", position=(0.02, 0, 0),
                            normal=(0, 0, -1), radius_m=0.01)
    scene = objects((extra,))
    captures = [batch(index, (contact(midpoint=(0.008, 0, 0)),))
                for index in range(3)]
    timeline = derive_automatic_contact_timeline(
        scene, captures, registry(), (), policy(
            capture_radius_m=0.02, derive_geometry_limits=True))
    assert len(timeline.spans) == 1


def test_legacy_policy_keeps_authored_radius_without_geometry_caps():
    from sensetwin.sensors.audio.automatic_contact_capture_geometry import (
        geometry_policy,
    )

    settings = policy(capture_radius_m=0.02, graph_normal_drift_deg=55.0)
    ports = tuple(
        Port(f"{member}{index}", member, position, (0, 0, -1), 0.01,
             position, (0, 0, -1))
        for member in ("A", "B")
        for index, position in enumerate(((0, 0, 0), (0.002, 0, 0))))
    assert geometry_policy(settings, ports) is settings


def test_legacy_timeline_preserves_explicit_capture_radius():
    from types import SimpleNamespace

    extra = SimpleNamespace(id="q", kind="point", position=(0.002, 0, 0),
                            normal=(0, 0, -1), radius_m=0.01)
    captures = [batch(index, (contact(midpoint=(0.0015, 0, 0)),))
                for index in range(3)]
    timeline = derive_automatic_contact_timeline(
        objects((extra,)), captures, registry(), (),
        policy(capture_radius_m=0.02, graph_normal_drift_deg=55.0))
    assert len(timeline.spans) == 1


def test_capture_and_graph_limits_follow_nearest_port_coverage():
    from sensetwin.sensors.audio.automatic_contact_capture_geometry import (
        geometry_policy,
    )
    ports = tuple(
        Port(f"{member}{axis}", member, position, (0, 0, -1), 0.01,
             position, (0, 0, -1))
        for member in ("A", "B")
        for axis, position in enumerate(((0, 0, 0), (0.02, 0, 0),
                                         (0.04, 0, 0))))
    settings = policy(capture_radius_m=0.1,
                      derive_geometry_limits=True,
                      graph_position_drift_m=0.5,
                      graph_normal_drift_deg=55.0)
    derived = geometry_policy(settings, ports)
    assert derived.capture_radius_m == pytest.approx(0.02)
    assert derived.graph_position_drift_m == pytest.approx(0.02)
    assert derived.graph_normal_drift_deg == pytest.approx(30.0)
    assert derived.graph_rotation_drift_deg == pytest.approx(15.0)
    assert settings.capture_radius_m == 0.1


