"""Production metadata projections with controlled contact traces."""
import json
import math

import numpy as np
import pytest

from metadata_fixtures import CASES
from physical_fixtures import renderer as renderer
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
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


def _no_case_check(*_):
    pass


def _rail_slab_pair(a, b, obs, table, pair):
    assert a.dims_m == (.025, .060, .025) and b.dims_m == (.24, .16, .018)
    assert b.support_boundary == "rail_supported"


def _thin_cylinder_pair(a, b, obs, table, pair):
    assert b.dims_m[:2] == (.043, .12) and obs.primary_radius_m == .00432
    expected = (0. if pair["damping_scale"] > 1
                else max(0., obs.contact_kd-320))
    assert b.mount_damping_ns_m == expected


def _block_pair(a, b, obs, table, pair):
    assert a.dims_m == (.06,)*3 and b.dims_m == (.07,)*3


def _porous_top_pair(a, b, obs, table, pair):
    assert b.dims_m[-1] == .006


def _slide_surface_pair(a, b, obs, table, pair):
    assert obs.separate_slide_surface and table is None


def _flat_pair(a, b, obs, table, pair):
    assert a.dims_m == b.dims_m == (.09, .045, .012)


def _rolling_cascade_pair(a, b, obs, table, pair):
    assert a.radius_m == .02 and obs.is_rolling_cascade


CASE_CHECKS = {0: _rail_slab_pair, 1: _thin_cylinder_pair, 4: _block_pair,
               11: _porous_top_pair, 12: _slide_surface_pair,
               13: _flat_pair, 14: _rolling_cascade_pair}


@pytest.mark.parametrize(
    "index, check",
    [(i, CASE_CHECKS.get(i, _no_case_check)) for i in range(len(CASES))],
    ids=[c["id"] for c in CASES])
@pytest.mark.parametrize("selection", tuple("ABCD"))
def test_source_metadata_compiles_to_body_pair(
        tmp_path, index, selection, check):
    case = CASES[index]
    spec = case["spec"]
    pair = spec["variants"][selection]
    ev = {"time_s": .02, "energy_j": .003, "v_impact_m_s": .3}
    drv = tmp_path/"driver.npz"
    np.savez(drv, times=[0., .02, .1], events_json=json.dumps({
        "power_source": pair["power_source"], "events": [ev]}))
    evidence = {}
    protocol = case["protocols"][selection]
    for name, doc in (("spec", spec), ("protocol", protocol)):
        path = tmp_path/(name+".json")
        path.write_text(json.dumps(doc), encoding="utf8")
        evidence[name+"_json"] = str(path)
    row = dict(driver=str(drv), evidence_files=evidence,
               scene_channels=case["channels"][selection], variant=selection)
    obs = extract_scene_observation(
        row, {"canonical": tmp_path, "contacts": tmp_path}, .12)
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    assert (a.shape, b.shape) == SHAPES[index]
    assert (a.material, b.material) == tuple(
        resolve_si_material(pair[key + "_material"]).name
        for key in ("specimen", "support"))
    assert a.mass_kg == pytest.approx(pair["specimen_mass_kg"])
    if pair["support_mass_kg"] is None:
        assert b.is_static and obs.target_mass_kg is None and b.mass_kg != .065
    else:
        mass = b.modal_mass_kg or b.mass_kg
        assert mass == pytest.approx(pair["support_mass_kg"])
    assert obs.reduced_contact_radius_m == pair["reduced_contact_radius_m"]
    assert obs.contact_mu == pair["mu_sliding"]
    assert table is None or table.material == obs.support_table_material
    check(a, b, obs, table, pair)
    plan = compile_two_body_impact_plan(
        resolve_si_material(a.material), resolve_si_material(b.material),
        a, b, [ImpactEvent(.02,.3,energy_j=.003)], table, obs.contact_kd,
        pair_contact_radius_m=obs.reduced_contact_radius_m)
    c, = plan.contacts
    assert .5*c.mass_eff_kg*c.velocity_m_s**2 == pytest.approx(.003)
    assert np.isfinite(plan.body_b.frequency_hz).all()


def test_evidence_ignores_other_variant_config(tmp_path):
    (tmp_path/"A_config.json").write_text("{}")
    row = dict(evidence_dir=tmp_path, variant="C")
    assert "config_json" not in _find_evidence_files(tmp_path, row)


def test_box_strike_offsets_follow_receiver_frame(tmp_path):
    case = CASES[2]
    evidence = {}
    protocol = case["protocols"]["C"]
    for name, doc in (("spec",case["spec"]),("protocol",protocol)):
        p = tmp_path/(name+".json")
        p.write_text(json.dumps(doc))
        evidence[name+"_json"] = p
    states = tmp_path/"poses.npz"
    poses = np.zeros((2,2,7))
    poses[:,0,:3] = [.4,.1,.1]   # receiver, rotated 90 degrees about z
    poses[:,0,5:] = math.sqrt(.5)
    poses[:,1,:3] = [.4,.165,.195]
    poses[:,1,6] = 1.
    np.savez(states, poses_xyzw=poses,
             object_order=["support","specimen"],fps=30.)
    evidence["states_npz"] = states
    driver = tmp_path/"driver.npz"
    event = {"time_s": .02, "energy_j": .003}
    np.savez(driver, times=[0., .02],
             events_json=json.dumps({"events": [event]}))
    row = dict(driver=driver, variant="C",
               scene_channels=case["channels"]["C"],
               evidence_files=evidence)
    paths = dict(canonical=tmp_path, contacts=tmp_path)
    obs = extract_scene_observation(row, paths, .12)
    event, = obs.events
    offsets = [event.rel_dx_m, event.rel_dy_m, event.rel_dz_m]
    np.testing.assert_allclose(offsets, [.065, 0., .095], atol=1e-12)


def test_idle_fracture_classifies_from_config(tmp_path):
    driver = tmp_path/"driver.npz"
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"scene":{"board":{},"piece_0":{}}}))
    np.savez(driver,times=[0.,.1],power_w=[0.,0.],event_energy_j=[0.,0.])
    row = dict(driver=driver, scene_channels=[],
               evidence_files={"config_json": config})
    paths = dict(canonical=tmp_path, contacts=tmp_path)
    obs = extract_scene_observation(row, paths, .15)
    assert obs.verified_non_contact
    assert obs.mechanism_kind == "soft_deform_fracture"


def _no_bubble_check(obs):
    pass


def _no_bubbles(obs):
    assert not np.any(obs.bubble_rate_48k)


@pytest.mark.parametrize(
    ("channels", "power", "work", "expected", "bubble_check"), [
        ([["impact", ["steel block", "bare basin"]]], 0., .017006,
         "solid_block_slide_impact", _no_bubbles),
        ([["fluid", ["liquid", "receiver"]],
          ["impact", ["liquid", "receiver"]]], .04, .000548,
         "fluid_basin_stir", _no_bubble_check),
        ([["fluid", ["liquid", "receiver"]],
          ["impact", ["object", "basin"]]], .08, .017006,
         "fluid_basin_stir", _no_bubble_check),
        ([], 0., 0., "silent_contact", _no_bubble_check),
    ], ids=["impact-slide", "fluid-stir", "fluid-impact", "silent"])
def test_basin_mechanism_follows_recorded_work(
        tmp_path, channels, power, work, expected, bubble_check):
    t = np.arange(64)*.05
    energy = np.zeros_like(t)
    energy[10] = work
    drv = tmp_path/"driver.npz"
    np.savez(drv,times=t,power_w=np.full_like(t,power),event_energy_j=energy)
    row = dict(driver=str(drv), scene_channels=channels)
    paths = dict(canonical=str(tmp_path), contacts=str(tmp_path))
    obs = extract_scene_observation(row, paths, 3.2)
    assert obs.mechanism_kind == expected
    assert obs.verified_non_contact == (not (work or power))
    assert sum(e.energy_j for e in obs.events) == pytest.approx(work)
    bubble_check(obs)


def test_unmetered_roll_renders_collision_audio(tmp_path, renderer):
    t = np.arange(30)*.02
    e = np.zeros_like(t)
    e[20] = .002
    drv, side = tmp_path/"driver.npz", tmp_path/"contact.npz"
    np.savez(drv,times=t,power_w=t*0,event_energy_j=e)
    np.savez(side, times=t, support_load_n=t*0+1.2,
             slip_speed_m_s=t*0, traversal_speed_m_s=t*0+.2)
    row = dict(driver=str(drv), contact_npz_path=str(side),
               scene_channels=[["roll", ["wood", "hardwood"]]])
    paths = dict(canonical=tmp_path, contacts=tmp_path)
    obs = extract_scene_observation(row, paths, .6)
    assert not len(obs.power_w_48k) and obs.events[0].energy_j == .002
    audio,_ = renderer.render_stream_window(obs)
    assert np.any(audio[:int(.39*SR)])
