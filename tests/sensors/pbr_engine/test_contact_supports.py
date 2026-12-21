"""Shared supports, holds and sliding contacts."""

from dataclasses import replace
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    compile_group_plan,
    components,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.loaded_contact import (
    held_receiver,
    _reconstruct_residual_pulse,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material


def test_shared_table_bank_is_swap_invariant():
    wood = resolve_si_material("hardwood")
    steel = resolve_si_material("steel")
    table = BodyGeometrySpec(wood.name, "flat_table", 25.0, (1.2, 0.8, 0.05))
    bw = BodyGeometrySpec(
        wood.name,
        "solid_block",
        0.2,
        (0.08, 0.06, 0.04),
        support_boundary="table_resting",
    )
    bs = BodyGeometrySpec(
        steel.name,
        "solid_block",
        0.2,
        (0.04, 0.04, 0.04),
        support_boundary="table_resting",
    )
    p_ws = compile_two_body_impact_plan(
        wood, steel, bw, bs, [ImpactEvent(0.01, 0.5)], table
    )
    p_sw = compile_two_body_impact_plan(
        steel, wood, bs, bw, [ImpactEvent(0.01, 0.5)], table
    )
    tw1 = np.array(p_ws.body_a.labels) == "table"
    tw2 = np.array(p_sw.body_a.labels) == "table"
    np.testing.assert_allclose(
        p_ws.body_a.frequency_hz[tw1],
        p_sw.body_a.frequency_hz[tw2],
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        p_ws.body_a.rt60_s[tw1], p_sw.body_a.rt60_s[tw2], rtol=1.0e-12
    )
    np.testing.assert_allclose(
        p_ws.body_a.gain_rad[tw1], p_sw.body_a.gain_rad[tw2], rtol=1.0e-12
    )


def _bench_group():
    """Two blocks resting on one bench, bound into one contact set."""
    objects, holds = cases.bench_objects(), cases.bench_holds()
    return compile_group_plan(
        objects,
        holds,
        preloads=cases.measured_preloads(objects, holds),
    )


def test_one_bench_carries_two_blocks_once():
    # A group is a connected component, so the bench its contacts reach is a
    # single member of one group. Its surface exists once there, which is the
    # structural fact the old two-bank plan had to fold numerically.
    plan = _bench_group()
    assert [item.group.id for item in plan.groups] == ["A+B+bench"]
    group = plan.groups[0]
    assert [member.id for member in group.group.members] == ["A", "B", "bench"]
    assert sum(member.id == "bench" for member in group.group.members) == 1
    assert len(group.group.contacts) == 2
    assert len(group.compiled.spec.elements) == 3
    assert len({element.id for element in group.compiled.spec.elements}) == 3


def test_two_blocks_without_a_hold_are_two_groups():
    # Without a sustained contact there is no contact set to share: the bench
    # and its blocks are separate groups and nothing is folded or doubled.
    parts = components(cases.bench_objects())
    assert [part.id for part in parts] == ["A", "B", "bench"]
    assert all(len(part.members) == 1 for part in parts)


def test_the_group_states_the_bench_member_once():
    # The assembled bank names one owner per mode, and the bench's element is
    # composed once: two drives cannot both own a bench surface.
    group = _bench_group().groups[0]
    owners = {label.split(".", 1)[0] for label in group.compiled.bank.labels}
    assert owners <= {"A", "B", "bench"}
    assert "bench" in owners
    bench_elements = [
        element
        for element in group.compiled.spec.elements
        if element.id.startswith("bench.")
    ]
    assert len(bench_elements) == 1


def _held_strike_pair():
    """A punch strike and the same strike followed by a 100 N hold."""
    wood = resolve_si_material("hardwood")
    al = resolve_si_material("aluminum")
    punch = BodyGeometrySpec(
        al.name, "solid_cylinder", 0.318, (0.025, 0.06, 0.025)
    )
    board = BodyGeometrySpec(
        wood.name,
        "flat_plate",
        0.45,
        (0.24, 0.16, 0.018),
        0.018,
        "rail_supported",
        rail_spacing_m=0.17,
        flexural_modulus_pa=1.2e9,
    )
    ev0 = ImpactEvent(0.01, 0.4, energy_j=0.003)
    ev1_hold = ImpactEvent(
        0.06,
        0.05,
        energy_j=1.0e-6,
        load_intervals=((0.0, 0.02, 100.0, 2.0e-6),),
    )
    p_single = compile_two_body_impact_plan(
        al, wood, punch, board, [ev0], pair_contact_radius_m=0.018
    )
    p_both = compile_two_body_impact_plan(
        al, wood, punch, board, [ev0, ev1_hold], pair_contact_radius_m=0.018
    )
    return p_single, p_both


def test_late_hold_keeps_the_earlier_footprint():
    p_single, p_both = _held_strike_pair()
    assert p_single.contacts[0].law.tau_c_s == pytest.approx(
        p_both.contacts[0].law.tau_c_s, rel=1.0e-12
    )
    np.testing.assert_allclose(
        p_single.body_b.per_event_pickup_gains[0],
        p_both.body_b.per_event_pickup_gains[0],
        rtol=1.0e-12,
    )


def test_held_contact_acts_after_onset():
    p_single, p_both = _held_strike_pair()
    sr = 48000
    n = int(0.12 * sr)
    pulse0 = np.zeros(120)
    pulse0[48:68] = 50.0 * np.sin(np.linspace(0, math.pi, 20))
    pulse1_zero = np.zeros(20)
    a_free = np.zeros(n)
    a_held = np.zeros(n)
    held_receiver(a_free, p_single, [pulse0], sr)
    held_receiver(a_held, p_both, [pulse0, pulse1_zero], sr)
    cut = int(0.06 * sr)
    # Prefix before t=0.06 s must match to floating-point precision.
    np.testing.assert_allclose(
        a_free[:cut], a_held[:cut], atol=1.0e-13, rtol=1.0e-12
    )
    # The 100 N hold damps the slab modes after onset.
    assert float(np.max(np.abs(a_held[cut:] - a_free[cut:]))) > 1.0e-4


def test_rail_supported_plan_has_zero_punch_mass():
    wood = resolve_si_material("hardwood")
    al = resolve_si_material("aluminum")
    punch = BodyGeometrySpec(
        al.name, "solid_cylinder", 0.318, (0.025, 0.06, 0.025)
    )
    ev0 = ImpactEvent(0.01, 0.4, energy_j=0.003)
    blk = BodyGeometrySpec(
        wood.name,
        "solid_block",
        0.45,
        (0.24, 0.16, 0.018),
        support_boundary="rail_supported",
    )
    p_blk = compile_two_body_impact_plan(
        al, wood, punch, blk, [ev0], pair_contact_radius_m=0.018
    )
    assert p_blk.punch_mass_kg == 0.0


def test_residual_pulse_honors_impulse_and_peak():
    sr = 48000
    res = _reconstruct_residual_pulse(0.095, 0.009, 12.0, sr)
    assert float(res.sum() / sr) == pytest.approx(0.095, rel=1.0e-5)
    assert float(np.max(res)) <= 12.05


def _slide_bodies():
    glass = resolve_si_material("glass")
    steel = resolve_si_material("steel")
    s_no_r = BodyGeometrySpec(
        glass.name, "solid_sphere", 0.08, (0.02, 0.02, 0.02)
    )
    plate = BodyGeometrySpec(
        steel.name,
        "flat_plate",
        5.0,
        (0.6, 0.4, 0.005),
        0.005,
        "table_resting",
    )
    table = replace(plate, shape="flat_table")
    return glass, steel, s_no_r, plate, table


def test_rolling_slide_plan_radiates_normal_pressure():
    glass, steel, s_no_r, plate, table = _slide_bodies()
    sp_plate = compile_two_body_slide_plan(
        glass, steel, s_no_r, plate, 0.2, rolling=True
    )
    sp_table = compile_two_body_slide_plan(
        glass, steel, s_no_r, table, 0.2, rolling=True
    )
    assert (
        sp_plate.structural_share > 0.5
        and sp_plate.normal_pressure_per_sqrt_w > 0.1
    )
    assert sp_plate.normal_pressure_per_sqrt_w == pytest.approx(
        sp_table.normal_pressure_per_sqrt_w, rel=1.0e-12
    )


def test_slide_cutoff_ignores_sphere_contact_radius():
    glass, steel, s_no_r, _, table = _slide_bodies()
    s_eq_r = replace(s_no_r, contact_radius_m=0.02)
    sp_table = compile_two_body_slide_plan(
        glass, steel, s_no_r, table, 0.2, rolling=True
    )
    sp_rep = compile_two_body_slide_plan(
        glass, steel, s_eq_r, table, 0.2, rolling=True
    )
    assert sp_table.cutoff_hz == pytest.approx(sp_rep.cutoff_hz, rel=1.0e-12)


def test_contact_stiffness_closes_the_slide_plan():
    glass, steel, s_no_r, plate, _ = _slide_bodies()
    sp_guided_0 = compile_two_body_slide_plan(
        glass,
        steel,
        s_no_r,
        plate,
        0.2,
        guided=True,
        contact_kd=None,
        smooth_patch=True,
    )
    sp_kd = compile_two_body_slide_plan(
        glass,
        steel,
        s_no_r,
        plate,
        0.2,
        guided=True,
        contact_kd=500.0,
        smooth_patch=True,
    )
    assert sp_kd.cutoff_hz < sp_guided_0.cutoff_hz
    assert sp_kd.pressure_corner_hz < sp_kd.cutoff_hz
    assert 0.0 < sp_kd.plate_work_share < 1.0
    np.testing.assert_allclose(
        sp_kd.receiver.rt60_s
        * math.pi
        * sp_kd.receiver.frequency_hz
        * sp_kd.receiver.loss_eta,
        math.log(1000.0),
        rtol=1.0e-12,
    )
