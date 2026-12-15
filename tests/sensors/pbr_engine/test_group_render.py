"""Group rendering: one native call per group and one direct radiation."""
from __future__ import annotations

from dataclasses import replace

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
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.group import (
    _bounded as render_bounded,
    render_group_plan,
)
from test_group_plan import measured_preloads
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
def _plan(objects, holds, events):
    return compile_group_plan(
        objects, holds, events,
        preloads=measured_preloads(objects, holds),
    )
def _bounded(plan, impact):
    """The plan's rows under the renderer's per-group passivity bound."""
    return render_bounded(plan, impact)

def test_group_pressure_is_finite_deterministic_and_clip_aligned(renderer):
    objects, holds, events = _split_groups()
    plan = _plan(objects, holds, events)
    impact = _impact((0.01, 0.02))
    first, meta = render_group_plan(renderer, plan, impact, 2 * SR, seed=7)
    second, _ = render_group_plan(renderer, plan, impact, 2 * SR, seed=7)
    assert first.shape == (2 * SR,)
    assert first.dtype == np.float32
    assert np.all(np.isfinite(first))
    assert float(np.max(np.abs(first))) > 0.0
    assert meta["events"] == 2
    np.testing.assert_array_equal(first, second)


def test_a_group_with_no_audio_band_mode_still_radiates_directly(renderer):
    objects = (
        cases.member("A", _silent_scene()),
        cases.member("B", _silent_scene()),
    )
    holds = (cases.hold("A.plate.p0", "B.plate.p0"),)
    event = cases.strike("A.plate.p0", "B.plate.p0", 0.01)
    plan = _plan(objects, holds, (event,))
    assert plan.diagnostics.n_events == 1
    assert plan.groups[0].compiled.bank.frequency_hz.size == 0
    pcm, meta = render_group_plan(
        renderer, plan, _impact((0.01,)), 9600, seed=1)
    assert float(np.max(np.abs(pcm))) > 0.0
    assert meta["modes"] == 0
    assert meta["events"] == 1


def test_zero_direct_radiation_leaves_a_modeless_group_silent(
        renderer, monkeypatch):
    objects = (
        cases.member("A", _silent_scene()),
        cases.member("B", _silent_scene()),
    )
    holds = (cases.hold("A.plate.p0", "B.plate.p0"),)
    event = cases.strike("A.plate.p0", "B.plate.p0", 0.01)
    plan = _plan(objects, holds, (event,))
    monkeypatch.setattr(renderer, "_radiate_contacts", lambda *args: None)
    pcm, meta = render_group_plan(
        renderer, plan, _impact((0.01,)), 9600, seed=1)
    assert np.all(pcm == 0.0)
    assert meta["modes"] == 0


def test_contact_drive_scale_is_applied_before_the_group_bound(
        renderer, monkeypatch):
    objects, holds, events = _split_groups()
    plan = _plan(objects, holds, events)
    impact = _impact((0.01, 0.02))
    scaled = replace(
        impact,
        contacts=tuple(
            replace(contact, drive_scale=0.25)
            for contact in impact.contacts
        ),
    )
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.group.bounded_pickups",
        lambda pickups, masses, contacts: pickups,
    )
    rows = _bounded(plan, scaled)
    for item in plan.groups:
        np.testing.assert_allclose(
            rows[item.group.id], 0.25 * item.pickups,
            rtol=1.0e-12, atol=1.0e-15,
        )


def _switch_scene(suffix):
    if suffix == "b":
        return cases.plate_scene(dims=(0.5, 0.35, 0.008))
    return cases.plate_scene()


def _switch_observation(kind):
    """Real authored timelines for old, new and switched contact sets."""
    duration = 0.12
    n = int(duration * SR)
    objects = [cases.member("A")]
    holds = []
    events = []
    preloads = []
    for suffix in kind:
        objects.append(cases.member(f"bench_{suffix}", _switch_scene(suffix)))
        start, end = (0.0, 0.06) if suffix == "a" else (0.06, duration)
        holds.append(cases.hold(
            f"bench_{suffix}.plate.p0", "A.block.p0", start, end - start))
        time_s = 0.01 if suffix == "a" else 0.06
        preloads.extend(measured_preloads(
            objects, holds[-1:], start_s=time_s - 0.001))
        events.append(DiscreteStrikeEvent(
            time_s, 0.0001, v_impact_m_s=0.5,
            contact=cases.strike(
                "A.block.p0", f"bench_{suffix}.plate.p0", time_s),
        ))
    return CausalSceneObservation(
        mechanism_kind="group_impact", duration_s=duration,
        n_samples=n, seed=11, group_objects=tuple(objects),
        group_holds=tuple(holds), events=events,
        group_preloads=tuple(preloads),
        power_w_48k=np.ones(n),
    )


def test_the_old_group_rings_and_the_new_one_starts_from_rest(renderer):
    switch = int(0.06 * SR)
    old_obs = _switch_observation("a")
    new_obs = _switch_observation("b")
    y_old, _ = renderer.render_stream_window(old_obs)
    y_new, _ = renderer.render_stream_window(new_obs)
    y_switch, _ = renderer.render_stream_window(_switch_observation("ab"))
    assert float(np.max(np.abs(y_old[:switch]))) > 0.0
    assert np.all(y_new[:switch] == 0.0)
    assert float(np.max(np.abs(y_new[switch:]))) > 0.0
    assert float(np.max(np.abs(y_old[switch:]))) > 0.0
    np.testing.assert_allclose(
        y_switch[switch:], y_old[switch:] + y_new[switch:],
        rtol=2.0e-6, atol=2.0e-7,
    )
    np.testing.assert_array_equal(y_switch[:switch], y_old[:switch])
    peak = _spectral_peak(y_old[switch:])
    plan = _plan(
        old_obs.group_objects, old_obs.group_holds,
        tuple(event.contact for event in old_obs.events),
    )
    modes = plan.groups[0].compiled.bank.frequency_hz
    assert float(np.min(np.abs(modes - peak))) <= max(15.0, 0.05 * peak)


def test_authored_timeline_is_prefix_exact(renderer):
    full_obs = _switch_observation("a")
    cut = int(0.06 * SR)
    full, _ = renderer.render_stream_window(full_obs)
    short_obs = replace(
        full_obs, duration_s=cut / SR, n_samples=cut,
        power_w_48k=np.ones(cut),
        group_holds=(cases.hold(
            "bench_a.plate.p0", "A.block.p0", 0.0, cut / SR),),
    )
    short, _ = renderer.render_stream_window(short_obs)
    np.testing.assert_array_equal(short, full[:cut])


def _spectral_peak(signal):
    spectrum = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(signal.size, 1.0 / SR)
    return float(frequencies[int(np.argmax(spectrum))])


def test_group_pressures_add_to_the_plan_pressure(renderer):
    objects, holds, events = _split_groups()
    plan = _plan(objects, holds, events)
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
    assembly, meta_a = renderer.render_stream_window(obs)
    group, meta_g = renderer.render_stream_window(
        _authored_observation("group_impact"))
    assert np.all(np.isfinite(assembly))
    assert float(np.max(np.abs(assembly))) > 0.0
    assert not np.array_equal(assembly, group)
    assert meta_a["modes"] == meta_g["modes"] == 2
    assert meta_g["groups"] == 1
