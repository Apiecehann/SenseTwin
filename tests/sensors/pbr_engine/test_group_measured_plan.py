"""Group plans consume measured pre-loads and report balance residuals."""
from __future__ import annotations

import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObjectError,
    GroupStaticsError,
    compile_group_plan,
    compile_group_timeline,
)


def _preload(load_n, *, time_s=0.0, duration_s=0.001):
    return MeasuredContactPreload(
        "bench.plate.p0", "A.block.p0", (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0), (0.0, 0.0, -load_n * duration_s),
        (0.0, 0.0, 0.0), duration_s, time_s, time_s + duration_s)


def _inputs():
    objects = (cases.member("bench", cases.plate_scene()), cases.member("A"))
    return objects, (cases.hold("bench.plate.p0", "A.block.p0"),)


def test_measured_preload_sets_the_contact_load_verbatim():
    objects, holds = _inputs()
    plan = compile_group_plan(
        objects, holds, preloads=(_preload(5.0),))
    group = plan.groups[0].group
    assert group.contacts[0].load_n == pytest.approx(5.0)
    assert group.statics.measured
    assert plan.diagnostics.measured_groups == ("A+bench",)
    assert plan.diagnostics.unexplained_load_groups == ("A+bench",)
    assert plan.diagnostics.max_force_residual_n > 1.0


def test_different_measured_preloads_compile_different_banks():
    objects, holds = _inputs()
    first = compile_group_plan(objects, holds, preloads=(_preload(2.0),))
    second = compile_group_plan(objects, holds, preloads=(_preload(4.0),))
    assert first.groups[0].compiled is not second.groups[0].compiled


def test_a_future_preload_is_not_selected_by_the_timeline():
    objects, holds = _inputs()
    contact = cases.strike("bench.plate.p0", "A.block.p0", time_s=0.01)
    event = DiscreteStrikeEvent(0.01, 0.001, contact=contact)
    future = _preload(5.0, time_s=0.02)
    with pytest.raises(GroupObjectError, match="precedes"):
        compile_group_timeline(
            objects, holds, (event,), 0.6, preloads=(future,))


def test_a_preload_from_another_group_does_not_cover_this_group():
    objects, holds = _inputs()
    other = MeasuredContactPreload(
        "other.plate.p0", "A.block.p0", (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 0.0, -1.0), (0.0, 0.0, 0.0), 0.001, 0.0, 0.001)
    with pytest.raises(GroupStaticsError, match="require measured"):
        compile_group_plan(objects, holds, preloads=(other,))
