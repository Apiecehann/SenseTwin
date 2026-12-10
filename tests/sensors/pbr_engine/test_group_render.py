"""Group rendering: one native call per group and one direct radiation."""
from __future__ import annotations

import numpy as np
import pytest

import group_cases as cases
from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    PortSpec,
    sealed_box_lid,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    CompiledGroupPlan,
    compile_group_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.drive import (
    bounded_pickups,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.group import (
    render_group_plan,
)

ENERGY_J = 0.005
SPEED_M_S = 0.6


@pytest.fixture
def renderer():
    return make_renderer()


def _impact(times):
    """One compiled contact per event, in the order the plan states."""
    wood = resolve_si_material("hardwood")
    striker = BodyGeometrySpec(wood.name, "solid_sphere", 0.05, (0.012,) * 3)
    plate = BodyGeometrySpec(
        wood.name, "flat_plate", 0.43, (0.4, 0.3, 0.005), 0.005,
    )
    events = [
        ImpactEvent(time, SPEED_M_S, energy_j=ENERGY_J) for time in times
    ]
    return compile_two_body_impact_plan(
        wood, wood, striker, plate, events, resolved_geometry=True,
    )


def _split_groups():
    """Two disconnected bench-and-block pairs with distinct modes."""
    objects = (
        cases.member("bench_a", cases.plate_scene()),
        cases.member("A"),
        cases.member(
            "bench_b", cases.plate_scene(dims=(0.5, 0.35, 0.008))),
        cases.member(
            "B", cases.block_scene(dims=(0.12, 0.09, 0.05),
                                   material="glass")),
    )
    holds = (
        cases.hold("bench_a.plate.p0", "A.block.p0"),
        cases.hold("bench_b.plate.p0", "B.block.p0"),
    )
    events = (
        cases.strike("A.block.p0", "bench_a.plate.p0", 0.01),
        cases.strike("B.block.p0", "bench_b.plate.p0", 0.02),
    )
    return objects, holds, events


def _silent_scene():
    """A thick steel plate: every bending mode sits above the audio band."""
    port = PortSpec("p0", "point", radius_m=0.01)
    element = ElementSpec(
        "plate", "plate", "steel", (0.05, 0.05, 0.03), boundary="free",
        thickness_m=0.03, ports=(port,),
    )
    return AssemblySpec(
        (element,), (), contact_ports=("plate.p0",),
        support_ports=("plate.p0",),
    )


def _bounded(plan, impact):
    """The plan's rows under the per-group passivity bound."""
    return bounded_pickups(
        {item.group.id: item.pickups for item in plan.groups},
        {item.group.id: item.compiled.bank.mass_kg for item in plan.groups},
        impact.contacts,
    )


def _native_calls(renderer):
    """Record the two banks of every native call, then render for real."""
    seen = []
    original = renderer._principled_native

    def spy(plan, n_samples, seating):
        seen.append(plan.body_a)
        assert plan.body_b.frequency_hz.size == 0
        assert plan.body_b.per_event_pickup_gains.shape[1] == 0
        return original(plan, n_samples, seating)

    renderer._principled_native = spy
    return seen


def test_two_disconnected_groups_get_one_native_call_each(renderer):
    objects, holds, events = _split_groups()
    plan = compile_group_plan(objects, holds, events)
    impact = _impact((0.01, 0.02))
    rows = _bounded(plan, impact)
    seen = _native_calls(renderer)
    _, meta = render_group_plan(renderer, plan, impact, 9600, seed=3)
    assert meta["groups"] == 2
    assert len(seen) == 2
    for bank in seen:
        assert any(
            np.array_equal(bank.frequency_hz, item.compiled.bank.frequency_hz)
            and np.array_equal(bank.per_event_pickup_gains,
                               rows[item.group.id])
            for item in plan.groups
        )
    assert len({bank.frequency_hz.tobytes() for bank in seen}) == 2


def test_one_group_gets_one_native_call(renderer):
    event = cases.strike("B.block.p0", "A.block.p0", 0.01)
    plan = compile_group_plan(
        cases.chain_objects(), cases.chain_holds(), (event,))
    impact = _impact((0.01,))
    rows = _bounded(plan, impact)
    seen = _native_calls(renderer)
    _, meta = render_group_plan(renderer, plan, impact, 4800, seed=1)
    assert meta["groups"] == 1
    assert len(seen) == 1
    np.testing.assert_array_equal(
        seen[0].per_event_pickup_gains, rows[plan.groups[0].group.id])


def test_group_pressure_is_finite_deterministic_and_clip_aligned(renderer):
    objects, holds, events = _split_groups()
    plan = compile_group_plan(objects, holds, events)
    impact = _impact((0.01, 0.02))
    first, meta = render_group_plan(renderer, plan, impact, 2 * SR, seed=7)
    second, _ = render_group_plan(renderer, plan, impact, 2 * SR, seed=7)
    assert first.shape == (2 * SR,)
    assert first.dtype == np.float32
    assert np.all(np.isfinite(first))
    assert float(np.max(np.abs(first))) > 0.0
    assert meta["events"] == 2
    np.testing.assert_array_equal(first, second)


def test_a_group_with_no_audio_band_mode_renders_silence(renderer):
    objects = (
        cases.member("A", _silent_scene()),
        cases.member("B", _silent_scene()),
    )
    holds = (cases.hold("A.plate.p0", "B.plate.p0"),)
    event = cases.strike("A.plate.p0", "B.plate.p0", 0.01)
    plan = compile_group_plan(objects, holds, (event,))
    assert plan.diagnostics.n_events == 1
    assert plan.groups[0].compiled.bank.frequency_hz.size == 0
    pcm, meta = render_group_plan(
        renderer, plan, _impact((0.01,)), 9600, seed=1)
    assert np.all(pcm == 0.0)
    assert meta["modes"] == 0
    assert meta["events"] == 1


def _switch_pair(time_s, suffix):
    """One bench and the same block, with this interval's contact set."""
    scene = cases.plate_scene()
    if suffix == "b":
        scene = cases.plate_scene(dims=(0.5, 0.35, 0.008))
    objects = (cases.member(f"bench_{suffix}", scene), cases.member("A"))
    holds = (cases.hold(f"bench_{suffix}.plate.p0", "A.block.p0"),)
    event = cases.strike(
        "A.block.p0", f"bench_{suffix}.plate.p0", time_s)
    return compile_group_plan(objects, holds, (event,))


def test_the_old_group_rings_and_the_new_one_starts_from_rest(renderer):
    switch = int(0.06 * SR)
    n = int(0.12 * SR)
    old = _switch_pair(0.01, "a")
    new = _switch_pair(0.06, "b")
    y_old, _ = render_group_plan(
        renderer, old, _impact((0.01,)), n, seed=11)
    y_new, _ = render_group_plan(
        renderer, new, _impact((0.06,)), n, seed=12)
    assert float(np.max(np.abs(y_old[:switch]))) > 0.0
    assert np.all(y_new[:switch] == 0.0)
    assert float(np.max(np.abs(y_new[switch:]))) > 0.0
    late = y_old[switch:]
    assert float(np.max(np.abs(late))) > 0.0
    peak = _spectral_peak(late)
    modes = old.groups[0].compiled.bank.frequency_hz
    assert float(np.min(np.abs(modes - peak))) <= max(15.0, 0.05 * peak)


def _spectral_peak(signal):
    spectrum = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(signal.size, 1.0 / SR)
    return float(frequencies[int(np.argmax(spectrum))])


def test_group_pressures_add_to_the_plan_pressure(renderer):
    objects, holds, events = _split_groups()
    plan = compile_group_plan(objects, holds, events)
    impact = _impact((0.01, 0.02))
    whole, _ = render_group_plan(renderer, plan, impact, 9600, seed=5)
    parts = []
    for group in plan.groups:
        single = CompiledGroupPlan(
            (group,), plan.events, plan.routed, plan.diagnostics)
        part, _ = render_group_plan(renderer, single, impact, 9600, seed=5)
        parts.append(part)
    np.testing.assert_allclose(
        whole, np.sum(parts, axis=0), rtol=1.0e-5, atol=1.0e-6)


def _authored_observation(kind):
    contact = ContactRecord(
        time_s=0.005, port_b="lid.center", normal=(0.0, 0.0, -1.0))
    return CausalSceneObservation(
        mechanism_kind=kind,
        duration_s=4800 / SR,
        n_samples=4800,
        seed=0,
        primary_material="hardwood",
        mass_kg=0.05,
        assembly_spec=sealed_box_lid(),
        events=[DiscreteStrikeEvent(
            0.005, 0.01, 1.0, 0.0003, contact=contact)],
    )


def test_the_assembly_entry_states_modes_without_direct_terms(renderer):
    obs = _authored_observation("assembly_impact")
    assembly, meta_a = renderer.render_mono_48k(obs)
    group, meta_g = renderer.render_mono_48k(
        _authored_observation("group_impact"))
    assert np.all(np.isfinite(assembly))
    assert float(np.max(np.abs(assembly))) > 0.0
    assert not np.array_equal(assembly, group)
    assert meta_a["modes"] == meta_g["modes"] == 2
    assert meta_g["groups"] == 1
