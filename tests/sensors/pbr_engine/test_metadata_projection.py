"""Production metadata projections with independently controlled contact traces."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.core.constants import RHO_AIR
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _block_frequencies,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.contact import (
    compute_two_body_contact_law,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.evidence_paths import (
    _find_evidence_files,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from test_physical_plan_gates import renderer

CASES = json.loads((Path(__file__).parent / "data/p1_body_evidence.json").read_bytes())
SHAPES = [
    ("solid_cylinder", "flat_plate"), ("solid_cylinder", "open_cyl_vessel"),
    ("solid_sphere", "closed_hollow_box"), ("solid_block", "thin_bowl_shell"),
    ("solid_block", "solid_block"), ("open_cyl_vessel", "thin_bowl_shell"),
    ("thin_bowl_shell", "wire_rack"), ("solid_block", "solid_block"),
    ("solid_block", "fixed_wall"), ("solid_sphere", "solid_sphere"),
    ("solid_sphere", "solid_block"), ("solid_sphere", "porous_mat"),
    ("solid_block", "flat_plate"), ("solid_block", "solid_block"),
    ("solid_sphere", "stair_tread"),
]


@pytest.mark.parametrize("index", range(len(CASES)), ids=[c["id"] for c in CASES])
@pytest.mark.parametrize("selection", tuple("ABCD"))
def test_source_to_compiled_pair(tmp_path, index, selection):
    case = CASES[index]
    spec = case["spec"]
    pair = spec["variants"][selection]
    ev = {"time_s": .02, "energy_j": .003, "v_impact_m_s": .3}
    drv = tmp_path/"driver.npz"
    np.savez(drv, times=[0., .02, .1], events_json=json.dumps({
        "power_source": pair["power_source"], "events": [ev]}))
    evidence = {}
    for name, doc in (("spec", spec), ("protocol", case["protocols"][selection])):
        path = tmp_path/(name+".json")
        path.write_text(json.dumps(doc), encoding="utf8")
        evidence[name+"_json"] = str(path)
    row = dict(driver=str(drv), evidence_files=evidence, scene_channels=case["channels"][selection], variant=selection)
    obs = extract_scene_observation(row, {"canonical": tmp_path, "contacts": tmp_path}, .12)
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    assert (a.shape, b.shape) == SHAPES[index]
    assert (a.material, b.material) == tuple(resolve_si_material(pair[key+"_material"]).name
                                               for key in ("specimen", "support"))
    assert a.mass_kg == pytest.approx(pair["specimen_mass_kg"])
    if pair["support_mass_kg"] is None:
        assert b.is_static and obs.target_mass_kg is None and b.mass_kg != .065
    else:
        assert (b.modal_mass_kg or b.mass_kg) == pytest.approx(pair["support_mass_kg"])
    assert obs.reduced_contact_radius_m == pair["reduced_contact_radius_m"]
    assert obs.contact_mu == pair["mu_sliding"]
    assert table is None or table.material == obs.support_table_material
    if index == 0:
        assert a.dims_m == (.025,.060,.025) and b.dims_m == (.24,.16,.018)
        assert b.support_boundary == "rail_supported"
    if index == 1:
        assert b.dims_m[:2] == (.043,.12) and obs.primary_radius_m == .00432
        assert b.mount_damping_ns_m == (0. if pair["damping_scale"] > 1 else max(0., obs.contact_kd-320))
    if index == 4:
        assert a.dims_m == (.06,)*3 and b.dims_m == (.07,)*3
    if index == 11:
        assert b.dims_m[-1] == .006
    if index == 12:
        assert obs.separate_slide_surface and table is None
    if index == 13:
        assert a.dims_m == b.dims_m == (.09,.045,.012)
    if index == 14:
        assert a.radius_m == .02 and obs.is_rolling_cascade
    plan = compile_two_body_impact_plan(resolve_si_material(a.material), resolve_si_material(b.material),
                a, b, [ImpactEvent(.02,.3,energy_j=.003)], table,
                obs.contact_kd, pair_contact_radius_m=obs.reduced_contact_radius_m)
    c, = plan.contacts
    assert .5*c.mass_eff_kg*c.velocity_m_s**2 == pytest.approx(.003)
    assert np.isfinite(plan.body_b.frequency_hz).all()


def test_directional_contact_and_rt60():
    mat = resolve_si_material("hardwood")
    a = BodyGeometrySpec(mat.name, "solid_block", .2, (.08,.07,.05), face_indentation=True)
    c = compute_two_body_contact_law(mat,mat,a,a,.3,.10,pair_contact_radius_m=.008)
    assert c.e_star_pa == pytest.approx(1.6e9/(2*(1-mat.poisson**2)))
    assert c.k_hertz == pytest.approx(4*c.e_star_pa*math.sqrt(.008)/3)
    bank = compile_body_resonator(mat,a)
    np.testing.assert_allclose(bank.rt60_s*np.pi*bank.frequency_hz*bank.loss_eta, np.log(1000))
    assert mat.wave_speed_m_s**2 == pytest.approx(mat.youngs_pa/mat.density_kg_m3)


def test_block_mobility_continuous_at_old_cutoff():
    mat = resolve_si_material("hardwood")
    dims = np.array([.09,.045,.012])
    f0 = min(f for _,f in _block_frequencies(mat,dims))
    sizes = dims*f0/5800
    def modes(scale):
        return np.sort([f for kind,f in _block_frequencies(mat,sizes*scale) if kind=="weyl"])
    lower, upper = modes(.99999), modes(1.00001)
    assert len(lower) == len(upper) == 18
    np.testing.assert_allclose(lower,upper,rtol=.00003)


def test_evidence_does_not_borrow_sibling_config(tmp_path):
    (tmp_path/"A_config.json").write_text("{}")
    assert "config_json" not in _find_evidence_files(tmp_path,dict(evidence_dir=tmp_path,variant="C"))


def test_box_strike_is_expressed_in_receiver_frame(tmp_path):
    case = CASES[2]
    evidence = {}
    for name, doc in (("spec",case["spec"]),("protocol",case["protocols"]["C"])):
        p = tmp_path/(name+".json")
        p.write_text(json.dumps(doc))
        evidence[name+"_json"] = p
    states = tmp_path/"poses.npz"
    poses = np.zeros((2,2,7))
    poses[:,0,:3] = [.4,.1,.1]   # receiver, rotated 90 degrees about z
    poses[:,0,5:] = math.sqrt(.5)
    poses[:,1,:3] = [.4,.165,.195]
    poses[:,1,6] = 1.
    np.savez(states,poses_xyzw=poses,object_order=["support","specimen"],fps=30.)
    evidence["states_npz"] = states
    driver = tmp_path/"driver.npz"
    np.savez(driver,times=[0.,.02],events_json=json.dumps({"events":[{"time_s":.02,"energy_j":.003}]}))
    obs = extract_scene_observation(dict(driver=driver, variant="C",scene_channels=case["channels"]["C"],
                                         evidence_files=evidence),dict(canonical=tmp_path,contacts=tmp_path),.12)
    event, = obs.events
    np.testing.assert_allclose([event.rel_dx_m,event.rel_dy_m,event.rel_dz_m],[.065,0.,.095],atol=1e-12)


def test_typed_idle_fracture_with_empty_channels(tmp_path):
    driver = tmp_path/"driver.npz"
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"scene":{"board":{},"piece_0":{}}}))
    np.savez(driver,times=[0.,.1],power_w=[0.,0.],event_energy_j=[0.,0.])
    obs = extract_scene_observation(dict(driver=driver,scene_channels=[],evidence_files={"config_json":config}),
                                    dict(canonical=tmp_path,contacts=tmp_path),.15)
    assert obs.verified_non_contact and obs.mechanism_kind == "soft_deform_fracture"


@pytest.mark.parametrize(("channels","power","work","expected"), [
    ([["impact",["steel block","bare basin"]]],0.,.017006,"solid_block_slide_impact"),
    ([["fluid",["liquid","receiver"]],["impact",["liquid","receiver"]]],.04,.000548,"fluid_basin_stir"),
    ([["fluid",["liquid","receiver"]],["impact",["object","basin"]]],.08,.017006,"fluid_basin_stir"),
    ([],0.,0.,"silent_contact"),
])
def test_basin_activity_and_recorded_work(tmp_path,channels,power,work,expected):
    t = np.arange(64)*.05
    energy = np.zeros_like(t)
    energy[10] = work
    drv = tmp_path/"driver.npz"
    np.savez(drv,times=t,power_w=np.full_like(t,power),event_energy_j=energy)
    obs = extract_scene_observation(dict(driver=str(drv),scene_channels=channels),
                                    {"canonical":str(tmp_path),"contacts":str(tmp_path)},3.2)
    assert obs.mechanism_kind == expected
    assert obs.verified_non_contact == (not (work or power))
    assert sum(e.energy_j for e in obs.events) == pytest.approx(work)
    if power == 0:
        assert not np.any(obs.bubble_rate_48k)


def test_unmetered_roll_with_collision(tmp_path,renderer):
    t = np.arange(30)*.02
    e = np.zeros_like(t)
    e[20] = .002
    drv, side = tmp_path/"driver.npz", tmp_path/"contact.npz"
    np.savez(drv,times=t,power_w=t*0,event_energy_j=e)
    np.savez(side,times=t,support_load_n=t*0+1.2,slip_speed_m_s=t*0,traversal_speed_m_s=t*0+.2)
    obs = extract_scene_observation(dict(driver=str(drv),contact_npz_path=str(side),
            scene_channels=[["roll",["wood","hardwood"]]]),{"canonical":tmp_path,"contacts":tmp_path},.6)
    assert not len(obs.power_w_48k) and obs.events[0].energy_j == .002
    audio,_ = renderer.render_mono_48k(obs)
    assert np.any(audio[:int(.39*SR)])


def test_signed_net_lid_area_and_single_application_of_modal_inertia():
    mat = resolve_si_material("thin_wood_shell")
    box = BodyGeometrySpec(mat.name,"closed_hollow_box",.260827,(.20,.16,.07),
                                  .003,"edge_clamped",modal_mass_kg=.052)
    ball = BodyGeometrySpec("vulcanized_rubber","solid_sphere",.104555,(.026,)*3)
    plan = compile_two_body_impact_plan(resolve_si_material(ball.material),mat,ball,box,
                [ImpactEvent(.02,.72,energy_j=.00335)],pair_contact_radius_m=.026)
    # Authored modal_mass_kg=0.052 is now consumed consistently for closed_hollow_box lid modes.
    m_lid = box.modal_mass_kg
    bank = plan.body_b
    ports = {p.frequency_hz:p for p in plan.contacts[0].volume_radiators}
    for label in ("plate_11", "cavity"):
        i = bank.labels.index(label)
        area = .20*.16/4
        expected = RHO_AIR*area*bank.per_event_pickup_gains[0,i]/(2*math.pi*bank.mass_kg[i])
        assert ports[bank.frequency_hz[i]].pressure_per_n == pytest.approx(expected)
    for label in ("plate_31", "plate_13"):
        i = bank.labels.index(label)
        assert bank.frequency_hz[i] not in ports
        assert bank.mass_kg[i] == pytest.approx(m_lid*2/3)
    assert bank.frequency_hz[bank.labels.index("plate_21")] not in ports


def test_backed_static_mat_reduced_mass_and_bandwidth():
    ball = BodyGeometrySpec("elastic_rubber","solid_sphere",.1,(.03,)*3)
    pad = BodyGeometrySpec("woven_textile_mat","porous_mat",.12,(.28,.28,.006),
                                  .006,"table_resting",is_static=True)
    work = .10959
    plan = compile_two_body_impact_plan(resolve_si_material(ball.material),resolve_si_material(pad.material),
               ball,pad,[ImpactEvent(.005,.1,energy_j=work)],pair_contact_radius_m=.03)
    c, = plan.contacts
    assert c.mass_eff_kg == pytest.approx(ball.mass_kg)
    assert .003 < c.law.tau_c_s < .007
    assert max(plan.body_b.rt60_s) <= .018 and plan.body_b.frequency_hz[0] < 220


@pytest.mark.parametrize("basis, resolved", [("physical_spec", True), ("equal_volume_cube", False)])
def test_resolved_pair_without_config_or_pair_radius(renderer, basis, resolved):
    from test_physical_plan_gates import observation
    from dataclasses import replace
    obs = replace(observation("wood"), primary_shape="solid_cylinder", secondary_shape="flat_plate",
                  primary_geometry_basis=basis, secondary_geometry_basis=basis,
                  primary_dims_m=(.025,.06,.025), secondary_dims_m=(.24,.16,.018),
                  support_boundary_b="rail_supported", target_mass_kg=.45)
    assert obs.reduced_contact_radius_m is None and not obs.scene_bodies
    _, meta = renderer.render_mono_48k(obs)
    assert meta["resolved_contact"] is resolved


def test_rail_constraints_and_bench_inertia_change_coupled_modes():
    from dataclasses import replace
    wood = resolve_si_material("hardwood")
    board = BodyGeometrySpec(wood.name,"flat_plate",.45,(.24,.16,.018),
                                     support_boundary="rail_supported",rail_spacing_m=.17,
                                     flexural_modulus_pa=1.2e9,fixture_mass_kg=4.87)
    table = BodyGeometrySpec(wood.name,"flat_table",34.56,(1.2,.8,.05))
    def bank(panel):
        return compile_body_resonator(wood,panel,table,resolved_contact=True)
    coupled = bank(board)
    mask = np.array(coupled.labels) == "rail_plate"
    assert 150 < min(coupled.frequency_hz[mask]) < 500
    assert min(coupled.frequency_hz) < min(bank(replace(board,fixture_mass_kg=0.)).frequency_hz)
    wider = bank(replace(board,rail_spacing_m=.20))
    assert min(wider.frequency_hz[np.array(wider.labels)=="rail_plate"]) < min(coupled.frequency_hz[mask])

def test_held_punch_single_strike_envelope_and_spectrum(renderer):
    from dataclasses import replace
    from scripts.measure_single_tap import measure
    from test_physical_plan_gates import observation

    # An anonymized rail-mounted slab with captured normal-load intervals.
    obs = observation("wood",points=[(-.0002,0.,.04)],mass_kg=.318086,target_mass_kg=.44928,
                      energy=.0029426,velocity=.04001,primary_shape="solid_cylinder",
                      secondary_shape="flat_plate",primary_dims_m=(.025,.06,.025),
                      secondary_dims_m=(.24,.16,.018),support_boundary_b="rail_supported",
                      support_table_material="hardwood",table_dims_m=(1.2,.8,.05),
                      primary_geometry_basis="physical_spec",secondary_geometry_basis="physical_spec",
                      support_flexural_modulus_pa=1.2e9,rail_spacing_m=.17,rail_radius_m=.008,
                      fixture_mass_kg=4.87,fixture_footprint_m=(.3,.23),fixture_thickness_m=.008,
                      fixture_offset_m=(0.,.1),reduced_contact_radius_m=.018)
    event = replace(obs.events[0],time_s=.02,measured_load=(.06836,.0035,37.25),
                    load_intervals=((0.,.0035,19.53,2.45e-6),(.00417,.005,14.14,2.45e-6),
                                    (.01250,.0005,16.14,2.45e-6)))
    obs = replace(obs,primary_material="aluminum",secondary_material="hardwood",events=[event])
    y,_ = renderer.render_mono_48k(obs)
    hit = measure(y,SR,event.time_s)
    assert hit["drop20_db"]>=25 and hit["tail"]["rms_dbfs"]<=-65
    assert 10<=hit["t30_ms"]<=22 and -11<=hit["peak_dbfs"]<=-7
    for attack in (hit["attack"],hit["peak_relative_hann"]["attack"]):
        assert 55<=attack["weight_pct"]<=80 and attack["mid_pct"]>=10
        assert 8<=attack["edge_pct"]<=25 and attack["max_240hz_pct"]<=50
