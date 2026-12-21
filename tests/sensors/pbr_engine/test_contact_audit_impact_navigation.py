import json
import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    C_AIR,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
    rigid_fields,
    tread_at_point,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from metadata_fixtures import CASES, extracted, observation
from physical_fixtures import renderer

def impact_pressure(renderer, plan, samples=SR//2):
    pressure, _, _, forces, derivatives = renderer._principled_native(plan, samples, np.ones(samples))
    renderer._radiate_contacts(pressure, plan, forces, derivatives, 17)
    return pressure


def test_coherent_box_panels_share_incident_work(renderer):
    wood, steel = material("thin_wood_shell"), material("steel")
    box = BodyGeometrySpec(wood, "closed_hollow_box", .06, (.04, .04, 1.2), .0005, "edge_clamped")
    ball = BodyGeometrySpec(steel, "solid_sphere", .1, (.015,)*3)
    hit = ImpactEvent(.005, 1., (.018, 0., 0.))
    plan = compile_two_body_impact_plan(steel, wood, ball, box, [hit], resolved_geometry=True)
    assert all(label.startswith("plate_") for label in plan.body_b.labels)
    c, = plan.contacts
    work = .5*c.mass_eff_kg*c.velocity_m_s**2
    assert work == pytest.approx(34.27e-6, rel=.002)
    p = impact_pressure(renderer, plan)
    emitted = 4*math.pi*np.sum(p**2)/(AIR_IMPEDANCE*SR)
    assert 0 < emitted <= work

    # Changing the reported work must not alter the waveform.
    changed = replace(plan, enclosure_work_j=(work * 1.e-10,))
    np.testing.assert_array_equal(p, impact_pressure(renderer, changed))


def test_an_enclosing_body_states_its_own_air():
    """The enclosure budget follows the scene, not the body's name."""
    wood, steel = material("thin_wood_shell"), material("steel")
    box = BodyGeometrySpec(wood, "closed_hollow_box", .06,
                           (.04, .04, 1.2), .0005, "edge_clamped")
    ball = BodyGeometrySpec(steel, "solid_sphere", .1, (.015,)*3)
    hit = ImpactEvent(.005, 1., (.018, 0., 0.))
    assert compile_body_resonator(wood, box).encloses_air
    assert not compile_body_resonator(steel, ball).encloses_air
    plan = compile_two_body_impact_plan(
        steel, wood, ball, box, [hit], resolved_geometry=True)
    assert len(plan.enclosure_work_j) == 1
    assert plan.enclosure_work_j[0] > 0.0
    assert not plan.body_a.encloses_air


def test_guided_dashpot_prefix_is_exact_before_landing(renderer):
    n = 4800
    hit = DiscreteStrikeEvent(.060, .001, .4, event_role="catchplate_landing")
    obs = replace(observation("guide"), n_samples=n, duration_s=n/SR, events=[hit],
                  primary_shape="solid_block", primary_dims_m=(.05, .05, .04),
                  secondary_shape="flat_plate", secondary_is_static=True, secondary_material="steel",
                  secondary_dims_m=(.4, .4, .008), separate_slide_surface=True,
                  slide_surface_material="hardwood", slide_dims_m=(.28, .19, .008),
                  scene_bodies={"specimen": {}, "support": {}}, contact_kd=1000.,
                  slip_speed_48k=np.full(n, .2), power_w_48k=np.full(n, .01))
    full = renderer.render_stream_window(obs)[0]
    cut = math.ceil(hit.time_s*SR)
    prefix = replace(obs, events=[], n_samples=cut, duration_s=cut/SR,
                     slip_speed_48k=obs.slip_speed_48k[:cut], power_w_48k=obs.power_w_48k[:cut])
    upper = renderer.render_stream_window(prefix)[0]
    assert np.any(upper)
    np.testing.assert_array_equal(upper, full[:cut])


def test_rail_hold_after_impact_stays_future(renderer):
    case = CASES[0]
    fields = rigid_fields(case["spec"], "A", case["protocols"]["A"])
    obs = replace(observation("wood"), **fields)
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    hit = ImpactEvent(.01, .04, energy_j=.003)
    def plan(intervals):
        return compile_two_body_impact_plan(a.material_prior, b.material_prior, a, b,
                [replace(hit, load_intervals=intervals)], table, pair_contact_radius_m=obs.reduced_contact_radius_m)
    free = plan(())
    delayed = plan(((.0006, .01, 20., 2e-6),))
    seated = plan(((0., .01, 20., 2e-6),))
    assert free.contacts[0].law == delayed.contacts[0].law
    # A hold at the strike's onset is the group's sustained contact (it
    # changes the modes), not a change to the impact pulse. The rail
    # family's Ritz seat is gone with its coupled bank.
    assert seated.contacts[0].law == free.contacts[0].law
    np.testing.assert_array_equal(free.body_b.per_event_pickup_gains, delayed.body_b.per_event_pickup_gains)
    cut = math.ceil((hit.time_s+.0006)*SR)
    full = impact_pressure(renderer, delayed, 2400)
    assert np.any(full[:cut])
    np.testing.assert_array_equal(impact_pressure(renderer, free, cut), full[:cut])
    assert np.any(full[cut:] != impact_pressure(renderer, free, 2400)[cut:])


def test_future_meter_bin_supplies_a_later_hold(tmp_path):
    case = CASES[0]
    pair = dict(case["spec"]["variants"]["A"], evidence_csv="loads.csv")
    pair.pop("evidence_csv_sha256", None)
    spec = dict(case["spec"], variants={"A": pair})
    evidence = {}
    for name, document in (("spec", spec), ("protocol", case["protocols"]["A"])):
        path = tmp_path/(name+".json")
        path.write_text(json.dumps(document))
        evidence[name+"_json"] = path
    (tmp_path/"loads.csv").write_text(
        "sample,impulse_n_s,loaded_duration_s,peak_force_n,interval_start_s\n"
        "1,0.02,0.001,30,0.0106\n")
    driver = tmp_path/"driver.npz"
    hit = dict(time_s=.01, bin_120hz=1, energy_j=.003, v_impact_m_s=.04)
    np.savez(driver, times=[0., .02], events_json=json.dumps({"events": [hit]}))
    obs = extract_scene_observation(dict(driver=driver, variant="A", scene_channels=case["channels"]["A"],
                                        evidence_files=evidence), dict(canonical=tmp_path, contacts=tmp_path), .03)
    event, = obs.events
    assert event.measured_load is None
    np.testing.assert_allclose(event.load_intervals, [[.0006, .001, 20., 0.]])


def test_config_spheres_resolve_to_a_tabletop(tmp_path):
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"scene": {
        "specimen": {"shape": "solid_sphere", "spawn": {"radius": .02, "mass_props": {"mass": .1}, "material": "phenolic_sphere"}},
        "support": {"shape": "solid_sphere", "spawn": {"radius": .033, "mass_props": {"mass": .4}, "material": "steel"}},
    }}))
    driver = tmp_path/"driver.npz"
    np.savez(driver, times=[0., .05], power_w=[.01, 0.], events_json=json.dumps({
        "power_source": "rolling", "events": [{"time_s": .025, "energy_j": .001}]}))
    obs = extract_scene_observation(dict(driver=driver, evidence_files={"config_json": config},
            scene_channels=[["roll", ["phenolic_sphere", "steel"]]]),
            dict(canonical=tmp_path, contacts=tmp_path), .1)
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    assert (a.shape, b.shape) == ("solid_sphere", "solid_sphere")
    assert (a.material, b.material, table.material) == ("phenolic_sphere", "steel", "hardwood")
    assert (a.mass_kg, b.mass_kg) == (.1, .4)
    assert (a.dims_m[0], b.dims_m[0]) == (.02, .033)


def test_pure_rolling_drives_the_backed_pad_shear(renderer):
    ball, rubber = material("phenolic_sphere"), material("vulcanized_rubber")
    a = BodyGeometrySpec(ball, "solid_sphere", .1, (.02,)*3)
    b = BodyGeometrySpec(rubber, "flat_plate", 1.4, (.4, .4, .008), .008, "fixed_static", is_static=True)
    plan = compile_two_body_slide_plan(ball, rubber, a, b, .4, rolling=True)
    assert plan.receiver.labels == ("pad_shear",)
    assert 0 < 2*math.pi*plan.normal_pressure_per_sqrt_w**2 <= AIR_IMPEDANCE
    obs = replace(observation("roll", []), primary_shape=a.shape, primary_dims_m=a.dims_m,
                  secondary_shape=b.shape, secondary_dims_m=b.dims_m, secondary_is_static=True,
                  support_boundary_b=b.support_boundary, secondary_material=rubber.name,
                  slide_surface_material=rubber.name, travel_speed_48k=np.full(4800, .2),
                  load_n_48k=np.ones(4800), slip_speed_48k=np.zeros(4800), duration_s=.1, n_samples=4800)
    signal, _ = renderer.render_stream_window(obs)
    assert 0 < np.max(abs(signal)) < 1.


def _box_impact(event):
    al, steel = material("aluminum"), material("steel")
    solid = .3**3 - .298**3
    box = BodyGeometrySpec(al, "closed_hollow_box",
                           al.density_kg_m3 * solid, (.3,)*3, .001)
    ball = BodyGeometrySpec(
        steel, "solid_sphere", .1, (.02,)*3, is_static=True)
    plan = compile_two_body_impact_plan(
        al, steel, box, ball, [event], resolved_geometry=True)
    expected = RHO_AIR*3/(8*math.pi*math.sqrt(3)*C_AIR) * solid/box.mass_kg
    return plan, expected


@pytest.mark.parametrize("speed", [1.3, 2.6])
def test_hollow_box_dipole_retains_unlimited_pressure(renderer, speed):
    plan, expected = _box_impact(ImpactEvent(.005, speed))
    assert plan.contacts[0].direct_pa_per_n_s == pytest.approx(expected)
    p = impact_pressure(renderer, plan)
    # The faster strike still exceeds full scale.
    peak = np.max(abs(p)) * GLOBAL_MIC_GAIN
    assert peak == pytest.approx(.8416 * speed / 1.3, rel=.001)
    estimate = 4 * math.pi * np.sum(p**2) / (AIR_IMPEDANCE * SR)
    assert estimate == pytest.approx(.014068 * (speed / 1.3)**2, rel=.001)
    raw = impact_pressure(renderer, replace(plan, enclosure_work_j=()))
    np.testing.assert_array_equal(p, raw)
    _check_modal_overdraw(renderer, plan)


def _check_modal_overdraw(renderer, plan):
    from sensetwin.sensors.audio.pbr_engine.physics.contact import (
        _restitution_from_hc_b,
    )
    from sensetwin.sensors.audio.pbr_engine.render.rigid.enclosure import (
        audit_isolated_impact,
    )
    from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
        ModalEnergyError,
    )
    seating = np.ones(SR // 2)
    _, pulses, _ = renderer._prepare_principled_pulses(
        plan, len(seating), seating)
    original = pulses.copy()
    contact, = plan.contacts
    m, v = contact.mass_eff_kg, contact.velocity_m_s
    assert m == pytest.approx(.06075)
    e = _restitution_from_hc_b(contact.law.diss_hc * v)
    impulse = pulses[0].sum() / SR
    mu = contact.pulse_mass_kg
    assert impulse == pytest.approx(mu * v * (1 + e), rel=2.e-6)
    work = audit_isolated_impact(plan, pulses[0], seating)
    outgoing = .5 * m * (v - impulse / m)**2
    loss = .5 * mu * v**2 * (1 - e**2)
    # Finite pulse duration lets the panel move during contact.
    total = outgoing + work + loss
    assert total <= .5 * m * v**2
    assert total == pytest.approx(.5 * m * v**2, rel=.0003)
    wrong = replace(plan.body_a, per_event_pickup_gains=(
        2 * plan.body_a.per_event_pickup_gains))
    with pytest.raises(ModalEnergyError, match="Rigid modal work"):
        audit_isolated_impact(replace(plan, body_a=wrong), pulses[0], seating)
    np.testing.assert_array_equal(pulses, original)


def test_prescribed_enclosure_impulse_is_exact(renderer):
    load = (.15, .001, 240.)
    plan, _ = _box_impact(ImpactEvent(.005, 1.3, measured_load=load))
    assert plan.contacts[0].pulse_mass_kg is None
    _, pulses, _ = renderer._prepare_principled_pulses(plan, SR, None)
    assert pulses.sum() / SR == pytest.approx(load[0], rel=1.e-14)


@pytest.mark.parametrize("axis", [0, 1], ids=["x-axis", "y-axis"])
def test_tread_selection_ignores_lateral_drift(tmp_path, axis):
    poses = np.zeros((10, 2, 7))
    poses[:, :, 6] = 1.
    poses[:, 0, axis] = .22
    poses[:, 0, 1-axis] = np.linspace(0., .004, len(poses))
    event = dict(time_s=.05, energy_j=.001, v_impact_m_s=.2)
    obs = extracted(tmp_path, 14, poses, [dict(event, kind="landing"), dict(event, kind="tread1_landing")])
    assert [e.contact_kd for e in obs.events] == [1000., 250.]
    # With a measured support envelope, even a large lateral offset has no
    # bearing on which tread is under the sphere.
    bounds = CASES[14]["protocols"]["C"]["step_bounds_m"]
    dims = [.48, .48, .09]
    dims[axis] = .68
    point = [.22, .22]
    point[axis] = .004
    assert tread_at_point(bounds, point, dims) == 1
    point[axis] = .46
    assert tread_at_point(bounds, point, dims) is None


@pytest.mark.parametrize(
    "description,expected",
    [("oak workbench asset", "hardwood"), ("steel workbench", "steel")],
    ids=["description", "material-token"])
def test_tabletop_description_resolves_to_a_material(description, expected):
    case = CASES[7]
    spec = dict(case["spec"], secondary_support={}, table={"material": description})
    fields = rigid_fields(spec, "A", case["protocols"]["A"])
    assert fields["support_table_material"] == expected
    fields["support_table_material"] = description
    _, _, bench = PBRPhysicalRenderer._contact_geometry(replace(observation("wood"), **fields))
    assert bench.material == expected
    _, _, bench = PBRPhysicalRenderer._contact_geometry(observation("wood", table_material=description))
    assert bench.material == expected
