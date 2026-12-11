"""Automatic groups trust event-time poses and coherent Newton loads."""
from __future__ import annotations

from dataclasses import replace

import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
    MeasuredSupportPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import LoadInterval
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import table_scene
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    ActiveSupport,
    ExternalSupportRecord,
    Group,
    GroupObjectError,
    GroupObjectFrame,
    ObjectPose,
    compose_group,
    compile_group_plan,
    compile_group_timeline,
)

_G = 9.81
_DURATION = 0.001


def _preload(load=5.0, *, start=0.009, port_a="bench.plate.p0",
             port_b="A.block.p0", position=(0.0, 0.0, 0.0),
             tangent=(0.0, 0.0)):
    impulse = (tangent[0]*_DURATION, tangent[1]*_DURATION,
               -load*_DURATION)
    return MeasuredContactPreload(
        port_a, port_b, position, (0.0, 0.0, -1.0),
        impulse, (0.0, 0.0, 0.0),
        _DURATION, start, start + _DURATION,
    )


def _support_preload(port="A.block.p1", load=None, *, start=0.009,
                     position=(0.0, 0.0, 0.0), moment=0.0):
    load = cases.MASS_KG * _G if load is None else load
    return MeasuredSupportPreload(
        port, position, (0.0, 0.0, 1.0),
        (0.0, 0.0, load * _DURATION),
        (moment * _DURATION, 0.0, 0.0),
        _DURATION, start, start + _DURATION,
    )


def _support(port="A.block.p1", *, start=0.0, end=0.1):
    interval = LoadInterval(0.0, end - start, 1.0, 0.0)
    return ExternalSupportRecord(
        start, port, (0.0, 0.0, 1.0), 0.02, 1, (interval,),
    )


def _event(time_s=0.01, port_a="bench.plate.p0", port_b="A.block.p0"):
    contact = cases.strike(port_a, port_b, time_s)
    return DiscreteStrikeEvent(time_s, 0.001, contact=contact)


def _inputs():
    objects = (cases.member("bench", cases.plate_scene()), cases.member("A"))
    return objects, (cases.hold("bench.plate.p0", "A.block.p0",
                                duration_s=0.1),)


def _frame(objects, time_s=0.01, position=(0.0, 0.0, 0.0)):
    moved = tuple(replace(item, pose=ObjectPose(position=position))
                  for item in objects)
    return GroupObjectFrame(time_s, moved)


def test_auto_event_uses_its_exact_object_frame():
    objects, holds = _inputs()
    event = _event()
    timeline = compile_group_timeline(
        objects, holds, (event,), 0.1,
        preloads=(_preload(position=(0.2, 0.0, 0.3)),),
        object_frames=(_frame(objects, position=(0.2, 0.0, 0.3)),),
        auto_measured=True,
    )
    member = timeline.intervals[0].plan.groups[0].group.members[1]
    assert member.pose.position == pytest.approx((0.2, 0.0, 0.3))


def test_auto_event_rejects_missing_and_mismatched_frames():
    objects, holds = _inputs()
    with pytest.raises(GroupObjectError, match="exactly one"):
        compile_group_timeline(
            objects, holds, (_event(),), 0.1, preloads=(_preload(),),
            auto_measured=True,
        )
    with pytest.raises(GroupObjectError, match="exactly one"):
        compile_group_timeline(
            objects, holds, (_event(),), 0.1, preloads=(_preload(),),
            object_frames=(_frame(objects, time_s=0.02),), auto_measured=True,
        )


def test_auto_frame_requires_every_member_once():
    objects, holds = _inputs()
    with pytest.raises(GroupObjectError, match="every group member"):
        compile_group_timeline(
            objects, holds, (_event(),), 0.1, preloads=(_preload(),),
            object_frames=(GroupObjectFrame(0.01, objects[:1]),),
            auto_measured=True,
        )


def test_auto_internal_preload_is_verbatim_and_never_analytic(monkeypatch):
    objects, holds = _inputs()
    import sensetwin.sensors.audio.pbr_engine.physics.group.plan as plan_module

    def forbidden(*args, **kwargs):
        raise AssertionError("automatic mode called analytic statics")

    monkeypatch.setattr(plan_module, "solve_statics", forbidden)
    plan = compile_group_plan(
        objects, holds, preloads=(_preload(7.25),), auto_measured=True,
    )
    group = plan.groups[0].group
    assert group.contacts[0].load_n == pytest.approx(7.25)
    assert group.statics.measured
    assert plan.diagnostics.auto_measured_groups == ("A+bench",)
    assert plan.diagnostics.unexplained_load_groups == ("A+bench",)


def test_auto_missing_internal_evidence_never_falls_back():
    objects, holds = _inputs()
    with pytest.raises(ValueError, match="cover every"):
        compile_group_plan(objects, holds, auto_measured=True)


def test_mixed_internal_and_support_windows_are_rejected():
    objects, holds = _inputs()
    with pytest.raises(GroupObjectError, match="coherent"):
        compile_group_plan(
            objects, holds, preloads=(_preload(),),
            supports=(_support(),),
            support_preloads=(_support_preload(start=0.008),),
            auto_measured=True,
        )


def test_latest_window_for_one_pair_is_selected():
    objects, holds = _inputs()
    timeline = compile_group_timeline(
        objects, holds, (_event(),), 0.1,
        preloads=(_preload(2.0, start=0.007), _preload(7.0)),
        object_frames=(_frame(objects),), auto_measured=True,
    )
    group = timeline.intervals[0].plan.groups[0].group
    assert group.contacts[0].load_n == pytest.approx(7.0)


def test_external_only_equilibrium_ignores_internal_forces():
    objects = (cases.member("A"),)
    support = _support(port="A.block.p0", start=0.0, end=0.1)
    plan = compile_group_plan(
        objects, supports=(support,),
        support_preloads=(_support_preload(port="A.block.p0"),),
        auto_measured=True,
    )
    residual = plan.groups[0].group.statics.force_residual_n
    assert residual == pytest.approx((0, 0, 0))
    assert plan.diagnostics.unexplained_load_groups == ()


def test_internal_preload_does_not_change_external_residual():
    objects, holds = _inputs()
    support = _support()
    evidence = (_support_preload(load=2 * cases.MASS_KG * _G),)
    plans = tuple(
        compile_group_plan(
            objects, holds, preloads=(_preload(load),),
            supports=(support,), support_preloads=evidence, auto_measured=True,
        )
        for load in (5.0, 50.0)
    )
    residuals = [plan.groups[0].group.statics.force_residual_n
                 for plan in plans]
    assert residuals[0] == pytest.approx((0.0, 0.0, 0.0))
    assert residuals[1] == pytest.approx(residuals[0])
    assert plans[0].groups[0].group.contacts[0].load_n == 5.0
    assert plans[1].groups[0].group.contacts[0].load_n == 50.0


def test_missing_support_evidence_is_rejected():
    with pytest.raises(GroupObjectError, match="no measured"):
        compile_group_plan(
            (cases.member("A"),), supports=(_support(port="A.block.p0"),),
            auto_measured=True,
        )


def test_external_residual_reports_unbalanced_weight():
    objects = (cases.member("A"),)
    support = _support(port="A.block.p0")
    plan = compile_group_plan(
        objects, supports=(support,),
        support_preloads=(_support_preload(port="A.block.p0", load=1.0),),
        auto_measured=True,
    )
    residual = plan.groups[0].group.statics.force_residual_n
    assert residual[2] == pytest.approx(1.0 - cases.MASS_KG * _G)
    assert plan.diagnostics.unexplained_load_groups == ("A",)


def test_grounded_group_skips_residual_and_unexplained_check():
    objects = (cases.member("bench", table_scene()), cases.member("A"))
    holds = (cases.hold("bench.plate.p0", "A.block.p0"),)
    plan = compile_group_plan(
        objects, holds, preloads=(_preload(),), auto_measured=True,
    )
    assert not plan.groups[0].group.statics.residual_evaluated
    assert plan.diagnostics.unevaluated_statics_groups == ("A+bench",)
    assert plan.diagnostics.unexplained_load_groups == ()
    assert plan.diagnostics.max_force_residual_n == 0.0


@pytest.mark.parametrize("load,tangent,mu,sliding", [
    (1.0, 0.25, 0.5, False),
    (1.0, 0.5, 0.5, False),
    (1.0, 0.6, 0.5, True),
    (1.0, 2.0, 0.0, True),
])
def test_auto_friction_uses_the_per_contact_cone(
        load, tangent, mu, sliding):
    objects, holds = _inputs()
    plan = compile_group_plan(
        objects, holds, preloads=(_preload(load, tangent=(tangent, 0.0)),),
        friction=mu, auto_measured=True,
    )
    group = plan.groups[0].group
    assert group.sliding is sliding
    assert group.statics.friction[0].sliding is sliding
    assert plan.diagnostics.sliding_groups == (("A+bench",) if sliding else ())


def test_grounded_group_still_evaluates_friction():
    objects = (cases.member("bench", table_scene()), cases.member("A"))
    holds = (cases.hold("bench.plate.p0", "A.block.p0"),)
    plan = compile_group_plan(
        objects, holds, preloads=(_preload(1.0, tangent=(2.0, 0.0)),),
        friction=0.5, auto_measured=True,
    )
    assert not plan.groups[0].group.statics.residual_evaluated
    assert plan.groups[0].group.sliding
    assert plan.diagnostics.sliding_groups == ("A+bench",)


def test_auto_friction_rejects_invalid_coefficients():
    objects, holds = _inputs()
    for value in (-0.1, float("nan")):
        with pytest.raises(ValueError, match="friction"):
            compile_group_plan(
                objects, holds, preloads=(_preload(),), friction=value,
                auto_measured=True,
            )


def test_support_junction_has_measured_profile_and_no_damping():
    objects = (cases.member("A"),)
    support = _support(port="A.block.p0")
    plan = compile_group_plan(
        objects, supports=(support,),
        support_preloads=(_support_preload(port="A.block.p0", load=3.0),),
        auto_measured=True,
    )
    group = plan.groups[0].group
    spec = compose_group(group)
    junction = next(item for item in spec.junctions
                    if item.kind == "support")
    assert junction.ports == ("A.block.p0",)
    assert junction.contact_profile.load_n == pytest.approx(3.0)
    assert junction.contact_profile.radius_m == pytest.approx(0.02)
    assert junction.damping_ns_m == 0.0
    assert group.loads[0].force_n == pytest.approx((0.0, 0.0, 3.0))


def test_duplicate_external_support_port_is_rejected():
    member = cases.member("A")
    support = ActiveSupport("A.block.p0", 1.0, 0.02, (0.0, 0.0, 1.0))
    group = Group("A", (member,), supports=(support, support))
    with pytest.raises(GroupObjectError, match="unique"):
        compose_group(group)


@pytest.mark.parametrize("load,radius", [(0.0, 0.02), (1.0, 0.0)])
def test_support_profile_requires_positive_load_and_radius(load, radius):
    with pytest.raises(GroupObjectError, match="positive"):
        ActiveSupport("A.block.p0", load, radius, (0.0, 0.0, 1.0))


def test_external_support_rejects_line_ports():
    member = cases.member("A", cases.line_scene(stiffness=1000.0))
    support = _support(port="A.plate.rail")
    with pytest.raises(GroupObjectError, match="point or area"):
        compile_group_plan(
            (member,), supports=(support,),
            support_preloads=(_support_preload(port="A.plate.rail"),),
            auto_measured=True,
        )


def test_support_intervals_activate_at_half_open_boundaries():
    objects = (cases.member("A"),)
    support = _support(port="A.block.p0", start=0.02, end=0.08)
    events = tuple(_event(time, "A.block.p0", "A.block.p0")
                   for time in (0.01, 0.03, 0.08))
    frames = tuple(_frame(objects, event.time_s) for event in events)
    timeline = compile_group_timeline(
        objects, (), events, 0.1, supports=(support,),
        support_preloads=(_support_preload(port="A.block.p0", start=0.029),),
        object_frames=frames, auto_measured=True,
    )
    assert [bool(item.plan.groups[0].group.supports)
            for item in timeline.intervals] == [False, True, False]
