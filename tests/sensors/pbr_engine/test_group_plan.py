"""Compile every contact set and route its strikes."""
from __future__ import annotations

import numpy as np
import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    clear_cache,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.component_cache import (
    ComponentBuildCache,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.port_signal import (
    drive_row,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    BoundaryLoad,
    GroupObjectError,
    compile_group_plan,
    components,
    contacts,
)


def measured_preloads(objects, holds=(), load_n=1.0, *,
                      validate_geometry=True, start_s=0.0):
    """Complete measured evidence for every authored contact in every part."""
    found = {}
    for hold in holds:
        for part in components(objects, (hold,)):
            for pair in contacts(part, validate_geometry=validate_geometry):
                found[(pair.port_a, pair.port_b)] = MeasuredContactPreload(
                    pair.port_a, pair.port_b, pair.position_m,
                    (0.0, 0.0, -1.0),
                    (0.0, 0.0, -load_n * 0.001), (0.0, 0.0, 0.0),
                    0.001, start_s, start_s + 0.001)
    return tuple(found.values())


def _plan(objects, holds=(), events=(), **kwargs):
    validate = kwargs.get("validate_geometry", True)
    kwargs.setdefault("preloads", measured_preloads(
        objects, holds, validate_geometry=validate))
    return compile_group_plan(objects, holds, events, **kwargs)


def _groups(plan):
    return {item.group.id: item for item in plan.groups}


def test_three_members_compile_into_one_group():
    plan = _plan(cases.chain_objects(), cases.chain_holds())
    assert [item.group.id for item in plan.groups] == ["A+B+C"]
    group = plan.groups[0]
    assert len(group.group.contacts) == 2
    assert group.compiled.bank.frequency_hz.size > 0
    assert plan.diagnostics.n_groups == 1
    assert plan.diagnostics.n_contacts == 2
    assert plan.diagnostics.shared_members == ()


def test_two_different_blocks_on_one_bench_are_one_group():
    objects = (
        cases.member("bench", cases.plate_scene(
            points=((0.0, 0.0, 0.0), (0.1, 0.0, 0.0)))),
        cases.member("A", cases.block_scene(dims=(0.08, 0.06, 0.03))),
        cases.member("B", cases.block_scene(
            dims=(0.12, 0.09, 0.05), material="glass"),
            position=(0.1, 0.0, 0.0)),
    )
    plan = _plan(objects, cases.bench_holds())
    assert [item.group.id for item in plan.groups] == ["A+B+bench"]
    group = plan.groups[0]
    assert [member.id for member in group.group.members] == [
        "A", "B", "bench",
    ]
    assert sum(member.id == "bench" for member in group.group.members) == 1
    assert len(group.group.contacts) == 2
    frequencies = group.compiled.bank.frequency_hz
    assert frequencies.size == 24
    assert np.all(np.isfinite(frequencies))
    assert plan.diagnostics.shared_members == ()


def test_the_same_spec_compiles_once_and_returns_the_same_object():
    clear_cache()
    first = _plan(cases.chain_objects(), cases.chain_holds())
    compiled = compile_assembly.cache_info().misses
    second = _plan(cases.chain_objects(), cases.chain_holds())
    assert compile_assembly.cache_info().misses == compiled
    assert compiled == 1
    assert second.groups[0].compiled is first.groups[0].compiled


def test_component_cache_reuses_builds_but_recompiles_group_banks():
    objects, holds = cases.chain_objects(), cases.chain_holds()
    preloads = measured_preloads(objects, holds)
    clear_cache()
    cold = compile_group_plan(objects, holds, preloads=preloads)
    clear_cache()
    cache = ComponentBuildCache()
    first = compile_group_plan(
        objects, holds, preloads=preloads, component_cache=cache)
    second = compile_group_plan(
        objects, holds, preloads=preloads, component_cache=cache)
    assert compile_assembly.cache_info().misses == 0
    assert cache.stats == {"hits": 3, "misses": 3, "entries": 3}
    assert first.groups[0].compiled is not second.groups[0].compiled
    np.testing.assert_allclose(
        first.groups[0].compiled.bank.frequency_hz,
        cold.groups[0].compiled.bank.frequency_hz, rtol=1.0e-13,
    )


def test_a_silent_group_is_legal():
    plan = compile_group_plan((cases.silent_member(),))
    assert len(plan.groups) == 1
    quiet = plan.groups[0]
    assert quiet.compiled.bank.frequency_hz.size == 0
    assert quiet.compiled.diagnostics.n_coordinates > 0


def test_a_silent_group_keeps_its_event_shape():
    event = cases.strike("silent.plate.p0", "A.block.p0")
    plan = compile_group_plan(
        (cases.silent_member(), cases.member("A")), (), (event,),
    )
    quiet = _groups(plan)["silent"]
    assert quiet.compiled.bank.frequency_hz.size == 0
    assert quiet.pickups.shape == (1, 0)
    assert len(plan.routed) == 2


def test_a_strike_inside_one_group_drives_the_pair():
    record = cases.strike("bench.plate.p0", "A.block.p0")
    plan = _plan(
        (cases.member("bench", cases.plate_scene()), cases.member("A")),
        (cases.hold("bench.plate.p0", "A.block.p0"),),
        (record,),
    )
    assert len(plan.routed) == 1
    routed = plan.routed[0]
    assert routed.group == "A+bench"
    assert len(routed.rows) == 2
    compiled = plan.groups[0].compiled
    first = drive_row(compiled, record, "bench.plate.p0")
    second = drive_row(compiled, record, "A.block.p0")
    assert set(routed.rows) == {first, second}
    bank = compiled.bank
    expected = (first[1] * bank.per_event_pickup_gains[first[0]]
                + second[1] * bank.per_event_pickup_gains[second[0]])
    np.testing.assert_allclose(plan.groups[0].pickups[0], expected)


def test_a_strike_across_groups_drives_each_side_once():
    record = cases.strike("A.block.p0", "B.block.p0")
    plan = _plan(
        cases.split_objects(), cases.split_holds(), (record,),
    )
    assert len(plan.routed) == 2
    assert {strike.group for strike in plan.routed} == {
        "A+bench_a", "B+bench_b",
    }
    assert all(len(strike.rows) == 1 for strike in plan.routed)


def test_a_hold_is_not_an_event():
    holds = cases.bench_holds()
    with pytest.raises(GroupObjectError):
        _plan(
            cases.bench_objects(), holds, (holds[0],),
        )


def test_a_measurement_is_not_an_event():
    record = ContactRecord(time_s=0.0, kind="measurement")
    with pytest.raises(GroupObjectError):
        compile_group_plan(cases.bench_objects(), (), (record,))


def test_a_strike_with_one_port_is_refused():
    record = ContactRecord(
        time_s=0.01, port_b="A.block.p0", normal=(0.0, 0.0, -1.0),
    )
    with pytest.raises(GroupObjectError):
        compile_group_plan(cases.bench_objects(), (), (record,))


def test_a_strike_on_an_unknown_port_is_rejected():
    record = cases.strike("A.block.nope", "B.block.p0")
    with pytest.raises(GroupObjectError):
        compile_group_plan(cases.bench_objects(), (), (record,))


def test_a_duplicate_member_id_is_rejected():
    with pytest.raises(GroupObjectError):
        compile_group_plan(
            (cases.member("A"), cases.member("A")),
        )


def test_a_repeated_contact_is_rejected():
    record = cases.hold("bench.plate.p0", "A.block.p0")
    with pytest.raises(GroupObjectError):
        _plan(
            (cases.member("bench", cases.plate_scene()), cases.member("A")),
            (record, record),
        )


def test_a_contact_with_no_stated_radius_is_rejected():
    bench = cases.member("bench", cases.port_scene(radius_m=None))
    block = cases.member("A", cases.port_scene(radius_m=None))
    with pytest.raises(GroupObjectError):
        _plan(
            (bench, block),
            (cases.hold("bench.plate.p0", "A.plate.p0"),),
        )


def test_abstract_bindings_can_opt_out_of_geometry_validation():
    bench = cases.member("bench", cases.plate_scene())
    block = cases.member("A", position=(0.0, 0.0, 0.5))
    holds = (cases.hold("bench.plate.p0", "A.block.p0"),)
    with pytest.raises(GroupObjectError, match="coincide"):
        compile_group_plan((bench, block), holds)
    plan = _plan((bench, block), holds, validate_geometry=False)
    assert len(plan.groups[0].group.contacts) == 1
    assert np.all(np.isfinite(plan.groups[0].compiled.bank.frequency_hz))


def test_a_boundary_load_changes_residual_not_measured_contact_load():
    objects = (cases.member("bench", cases.plate_scene()), cases.member("A"))
    holds = (cases.hold("bench.plate.p0", "A.block.p0"),)
    base = _plan(objects, holds).groups[0].group
    loaded = _plan(
        objects, holds,
        loads=(BoundaryLoad("A.block.p0", (0.0, 0.0, -5.0)),),
    ).groups[0].group
    assert loaded.contacts[0].load_n == base.contacts[0].load_n
    assert loaded.statics.force_residual_n[2] == pytest.approx(
        base.statics.force_residual_n[2] + 5.0)


def test_a_side_grip_is_a_measured_residual_not_analytic_sliding():
    objects = (cases.member("bench", cases.plate_scene()), cases.member("A"))
    holds = (cases.hold("bench.plate.p0", "A.block.p0"),)
    plan = _plan(
        objects, holds,
        loads=(BoundaryLoad("A.block.p0", (100.0, 0.0, 0.0)),),
        friction=0.5,
    )
    assert plan.diagnostics.sliding_groups == ()
    assert plan.groups[0].group.statics.force_residual_n[0] == pytest.approx(
        -100.0)


def test_a_boundary_load_on_an_unknown_member_is_rejected():
    with pytest.raises(GroupObjectError):
        compile_group_plan(
            (cases.member("A"),),
            loads=(BoundaryLoad("ghost.block.p0", (0.0, 0.0, -1.0)),),
        )
