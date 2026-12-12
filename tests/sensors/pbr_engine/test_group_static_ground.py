"""A kinematic static member is grounded even without leg junctions."""
from __future__ import annotations

from dataclasses import replace

import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    compile_group_plan,
    components,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.plan import _free_body


def test_static_member_weight_is_excluded_and_residual_is_unevaluated():
    bench = replace(cases.member("bench", cases.plate_scene()), is_static=True)
    objects = (bench, cases.member("A"))
    holds = (cases.hold("bench.plate.p0", "A.block.p0"),)
    weights = _free_body(components(objects, holds)[0])
    assert len(weights) == 1
    assert weights[0].weight_n == pytest.approx(cases.MASS_KG * 9.81)
    plan = compile_group_plan(
        objects, holds, preloads=(cases.preload(holds[0]),),
        auto_measured=True,
    )
    assert not plan.groups[0].group.statics.residual_evaluated
    assert plan.diagnostics.unevaluated_statics_groups == ("A+bench",)
    assert plan.diagnostics.unexplained_load_groups == ()
    assert plan.diagnostics.max_force_residual_n == 0.0


def test_abstract_measured_ports_can_skip_position_validation():
    bench = replace(cases.member("bench", cases.plate_scene()), is_static=True)
    objects = (bench, cases.member("A"))
    holds = (cases.hold("bench.plate.p0", "A.block.p0"),)
    preload = replace(cases.preload(holds[0]), position_m=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="position differs"):
        compile_group_plan(objects, holds, preloads=(preload,),
                           auto_measured=True)
    plan = compile_group_plan(objects, holds, preloads=(preload,),
                              auto_measured=True, validate_geometry=False)
    assert plan.groups
