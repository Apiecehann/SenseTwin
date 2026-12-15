import json
import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.distributed_contact import render_grains
from sensetwin.sensors.audio.pbr_engine.granular_evidence import _discharge, solver_contacts
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)


def fixture(material="stone", radius=.008, source=160, bed=0):
    times = np.arange(90)/30.
    angles = np.interp(times, [0., .2, .75, 1.5, 2.2], [0., 0., 78., 78., 135.])
    samples = []
    for t, a in zip(times, np.deg2rad(angles)):
        c, s = np.cos(a), np.sin(a)
        samples.append(dict(time_s=t, rotation=[[c, 0, s], [0, 1, 0], [-s, 0, c]],
                            contact=[0, 0, .07 if t == 0 else .26], width=.01))
    scene = dict(simulation=dict(fps=30, particle_count=source+bed, source_count=source, bed_count=bed,
                                 settled_source_fill_height_fraction=.8 if source else 0.,
                                 settled_bed_fill_height_fraction=.65 if bed else 0.,
                                 source_geometry=dict(material=material, radius=radius, cup_radius=.04,
                                                      cup_height=.10, receiver_radius=.10, receiver_height=.06)))
    return dict(scene=scene, samples=samples, row={}, metadata={}, channels=[("granular", ("grains",))],
                times=times, watts=np.zeros(len(times)), joules=np.zeros(len(times)), arrivals=None)


def solve(data, duration=3., funnel=False):
    obs = CausalSceneObservation("granular_flow", duration, round(SR*duration), 3251)
    if funnel:
        obs.scene_bodies = {"funnel_wall": dict(dims_m=(.08, .08, .08), center_m=(0, 0, .13)),
                            "support": dict(dims_m=(.16, .16, .06), center_m=(0, 0, .03))}
    return solver_contacts(obs, **data)


def render(obs):
    renderer = object.__new__(PBRPhysicalRenderer)
    pcm, _ = renderer.render_stream_window(obs)
    budget = np.zeros(len(pcm))
    for track in (obs.power_w_48k, obs.aux_power_w_48k):
        budget += track/SR
    for e in obs.events:
        budget[round(e.time_s*SR)] += e.energy_j
    radiated = 4*math.pi*(pcm.astype(float)/GLOBAL_MIC_GAIN)**2/(SR*AIR_IMPEDANCE)
    assert np.max(np.cumsum(radiated-budget)) < 1.e-10
    assert np.isfinite(pcm).all() and max(abs(pcm)) < .90
    return pcm


def energy(x):
    return np.sum(x.astype(float)**2)


def _centroid(x):
    f = np.fft.rfftfreq(len(x), 1/SR)
    return np.average(f, weights=abs(np.fft.rfft(x))**2)


def test_discharge_releases_only_exposed_inventory():
    t = np.arange(180)/60.
    repose = math.atan(.5)
    angle = np.where(t < 1., repose-.001, np.where(t < 2., repose+.35, 2.5))
    count = np.array(list(_discharge(angle, t, .04, .10, .98, 400, .001, .5, .3)))
    assert not count[:60].any()
    assert 0 < count[60:95].sum() < 400
    assert not count[95:120].any() and count.sum() == 400
    assert np.all(count >= 0)


def _coarse_landing():
    data = fixture()
    data["watts"][60:65] = 1.     # compressed DEM landing frames
    return solve(data)


def test_coarse_landing_conserves_grain_inventory():
    o = _coarse_landing()
    counts = Counter(e.event_role for e in o.events)
    assert counts["dry_chute_grain"] == counts["grain"] + counts["grain_pair"]
    assert counts["dry_chute_grain"] == 160
    assert counts["grain"] and counts["grain_pair"]
    direct = [e for e in o.events if e.event_role == "grain"]
    assert np.ptp([e.time_s for e in direct]) > .6
    bed, pulses, _ = render_grains(o, SR, GLOBAL_MIC_GAIN)
    assert not np.any(bed)
    assert np.count_nonzero(pulses) < .5*len(pulses)
    render(o)


def test_grain_impulse_energy_is_kinetic():
    o = _coarse_landing()
    direct = [e for e in o.events if e.event_role == "grain"]
    for e in direct:
        kinetic = .5*o.grain_mass_kg*e.v_impact_m_s**2
        assert e.energy_j == pytest.approx(kinetic)


def test_arrival_root_spends_only_matched_video_work(tmp_path):
    data = fixture("sand", .00045, 50000, 100000)
    t = data["times"]
    power = data["watts"]
    power[60:65] = 1.
    driver = tmp_path/"driver.npz"
    np.savez(driver, times=t, power_w=power, event_energy_j=t*0, video_sha256="matched")
    motion = tmp_path/"motion.json"
    motion.write_text(json.dumps({"samples": data["samples"]}))
    rows = [{"time_s": .11, "arrival_count": 1, "kinetic_arrival_j": 8.e-7},
            {"time_s": .8, "arrival_count": 4000, "kinetic_arrival_j": .012}]
    for folder, sha in (("receiver1", "other"), ("receiver2", "matched")):
        p = tmp_path/"measured"/folder/"arrival_proxy.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"target_video_sha256": sha, "observations": rows if sha=="matched" else []}))
    r = dict(driver=str(driver), scene_channels=data["channels"], scene=data["scene"],
             evidence_files={"motion_json": str(motion)})
    res = dict(canonical=tmp_path, contacts=tmp_path, arrivals=tmp_path/"measured")
    o = extract_scene_observation(r, res, 3.)
    assert o.grain_radius_m == .00045
    assert sum(e.energy_j for e in o.events) == pytest.approx(8.e-7)
    assert o.power_w_48k.sum()/SR == pytest.approx(.012)
    assert not np.any(o.power_w_48k[SR:])
    y = render(o)
    assert energy(y[round(.11*SR):round(.14*SR)]) > 0
    assert np.count_nonzero(y[round(.80*SR):round(.83*SR)]) > .02*SR
    np.testing.assert_array_equal(render(extract_scene_observation(r, res, .8113)), y[:round(.8113*SR)])


def _funnel_data():
    data = fixture("rice", .00069, 40000)
    data["watts"][57:65] = .035
    return data


def test_funnel_wall_precedes_spout():
    o = solve(_funnel_data(), funnel=True)
    assert np.any(o.aux_power_w_48k[:SR])
    assert not np.any(o.power_w_48k[:SR])
    rim = min(e.time_s for e in o.events if e.event_role == "rim_packet")
    assert rim < np.flatnonzero(o.aux_power_w_48k)[0]/SR


def test_funnel_flow_stops_when_wedge_drains():
    data = _funnel_data()
    y = render(solve(data, funnel=True))
    assert energy(y[SR//2:SR]) > 0
    assert energy(y[round(1.8*SR):2*SR]) > 0
    assert max(abs(y[round(1.40*SR):round(1.5*SR)])) < 1.e-7
    data["row"]["variant_prompt"] = "Pale polymer funnel"
    other = render(solve(data, funnel=True))
    assert np.corrcoef(y[:SR], other[:SR])[0, 1] < .95


def _bead_data(water):
    data = fixture("bead", .006, 200)
    data["scene"]["water_coupling"] = water
    return data


def _role_time(obs, role):
    return next(e.time_s for e in obs.events if e.event_role == role)


def test_wet_bead_entry_orders_contacts():
    dry = solve(_bead_data(False))
    wet = solve(_bead_data(True))
    names = ("dry_chute_grain", "water_slap", "submerged_floor")
    counts = Counter(e.event_role for e in wet.events)
    assert [counts[name] for name in names] == [200, 200, 200]
    assert "water_slap" not in {e.event_role for e in dry.events}
    assert _role_time(wet, "dry_chute_grain") < _role_time(wet, "water_slap")
    assert _role_time(wet, "water_slap") < _role_time(wet, "submerged_floor")


def test_bead_variant_sets_frosted_glass():
    data = _bead_data(True)
    y = render(solve(data))
    data["row"]["variant_prompt"] = "Frosted glass beads"
    glass = solve(data)
    assert glass.primary_material == "frosted_glass"
    assert np.corrcoef(y, render(glass))[0, 1] < .95


def _gripper_over_bed():
    data = fixture(source=0, bed=600)
    data["channels"] += [("impact", ("steel block", "gravel"))]
    data["joules"][[1, 45]] = [5.e-5, .003]
    data["watts"][[1, 45]] = [.003, .08]
    return data


def test_static_gripper_rejects_settling_impact():
    data = _gripper_over_bed()
    for s in data["samples"][42:]:
        s["width"] = .04
    y = render(solve(data))
    assert not np.any(y[:SR])
    assert max(abs(y[SR:])) > .01
    spectrum = abs(np.fft.rfft(y))**2
    freqs = np.fft.rfftfreq(len(y), 1/SR)
    assert spectrum[freqs < 6000].sum() > .5*spectrum.sum()


def test_static_gripper_sounds_on_immediate_release():
    data = _gripper_over_bed()
    for s in data["samples"][1:]:
        s["width"] = .04
    assert np.any(render(solve(data))[:SR])


def test_unloaded_scoop_tip_spends_only_landing_work():
    data = fixture("kidney", .006, source=0, bed=600)
    data["metadata"] = {"declared_physical_parameters": {"has_scoop": True, "scoop_friction": .3}}
    for i, s in enumerate(data["samples"]):
        s["contact"][2] = .26 if i < 3 or i > 42 else .13
        if i < 42:
            s["rotation"] = np.eye(3).tolist()
    data["watts"][10:30] = .10
    data["watts"][50:56] = .72
    data["joules"][50:56] = .008
    o = solve(data)
    assert not np.any(o.power_w_48k[round(1.6*SR):])
    tip = [e for e in o.events if e.event_role == "grain_pair"]
    assert sum(e.energy_j for e in tip) == pytest.approx(.048)
    y = render(o)
    assert np.mean(y[round(1.65*SR):round(1.95*SR)]**2) < .4*np.mean(y[SR//2:SR]**2)
    data["row"]["variant_prompt"] = "Pale polymer scoop"
    assert np.corrcoef(render(solve(data))[:SR], y[:SR])[0, 1] < .95


def _poured_cup():
    data = fixture("sunflower", .007)
    data["metadata"] = {"declared_physical_parameters": {"has_cup": True}}
    data["channels"].append(("impact", ("cup", "table")))
    data["watts"][3] = .04
    data["joules"][55:60] = .015
    data["joules"][-2] = .002
    for s in data["samples"][-6:]:
        s["rotation"] = np.eye(3).tolist()
        s["contact"][2] = .11
    return data


def test_empty_cup_hover_omits_set_down():
    hover = solve(_poured_cup())
    assert any(e.time_s < .2 for e in hover.events)
    assert any(e.event_role == "grain" for e in hover.events)
    assert not np.any(render(hover)[round(2.05*SR):])


def test_empty_cup_return_sets_down_once():
    data = _poured_cup()
    for s in data["samples"][-6:]:
        s["contact"][2] = .07
    returned = solve(data)
    assert sum(e.event_role == "set_down" for e in returned.events) == 1


def _loaded_rake():
    data = fixture(source=0, bed=700)
    for i, s in enumerate(data["samples"]):
        s["contact"][2] = .15 if 10 <= i < 25 else .29
        s["rotation"] = np.eye(3).tolist()
    data["watts"][[1, 11, 12]] = [.003, .08, .10]
    return data


def test_loaded_rake_stays_quiet_above_bed():
    y = render(solve(_loaded_rake()))
    assert not np.any(y[:SR//4])


def test_loaded_rake_head_material_changes_tone():
    data = _loaded_rake()
    metal = render(solve(data))
    data["row"]["variant_prompt"] = "Wooden rake head"
    wooden = render(solve(data))
    assert np.corrcoef(metal, wooden)[0, 1] < .95


def test_canonical_finish_needs_no_release_captions():
    data = fixture("bead", .006)
    data["scene"]["description"] = "磨砂玻璃珠的外观对照"
    assert solve(data).primary_material == "frosted_glass"


def _tray_bead():
    data = fixture("bead", .006, source=0, bed=300)
    data["channels"] = [("granular", ("tray", "bead"))]
    data["watts"][10:50] = .012
    return data, "Wooden beads", lambda o: o.primary_material


def _closed_cup():
    data = fixture("chickpea", .006, source=300, bed=0)
    data["channels"] = [("granular", ("cup wall",))]
    data["watts"][10:50] = .012
    return data, "Polymer cup", lambda o: o.source_body_material


@pytest.mark.parametrize("build", [_tray_bead, _closed_cup],
                         ids=["tray-bead", "closed-cup"])
def test_material_change_lowers_grain_centroid(build):
    data, variant, material_of = build()
    y = render(solve(data))
    data["row"]["variant_prompt"] = variant
    other = solve(data)
    assert material_of(other) in {"rigid_chute", "wood_medium"}
    z = render(other)
    assert np.corrcoef(y, z)[0, 1] < .95
    assert _centroid(z) < _centroid(y)


def _wet_bead_stream():
    data = fixture("bead", .006, 240)
    data["scene"]["water_coupling"] = True
    return data, False


def _dry_funnel_stream():
    data = fixture("rice", .00069, 30000)
    data["scene"]["water_coupling"] = False
    return data, True


def _dry_bead_stream():
    data = fixture("bead", .006, 240)
    data["scene"]["water_coupling"] = False
    return data, False


@pytest.mark.parametrize(
    "build", [_wet_bead_stream, _dry_funnel_stream, _dry_bead_stream],
    ids=["wet-bead", "dry-funnel", "dry-bead"])
def test_grain_stream_prefix_ignores_future_changes(build):
    data, funnel = build()
    y = render(solve(data, funnel=funnel))
    cut = .87135
    for s in data["samples"]:
        if s["time_s"] > cut:
            s["rotation"] = np.eye(3).tolist()
    data["watts"][data["times"] > cut] = 10.
    z = render(solve(data, cut, funnel))
    assert np.any(z)
    np.testing.assert_array_equal(z, y[:len(z)])


def test_declared_mesh_uses_floor_gauge():
    ev_g = [DiscreteStrikeEvent(0.1, 0.002, event_role="grain")]
    obs_usd_basin = CausalSceneObservation(
        "granular_flow", 0.3, int(0.3 * SR), 7, granular_submode="block_drop",
        primary_material="mineral_stone", secondary_material="steel",
        support_dims_m=(0.192, 0.192, 0.083), vessel_floor_thickness_m=0.003,
        scene_bodies={"support": {"asset": "basin.usda", "basis": "usda", "shape": "solid_block", "primitives": ("Mesh",), "dims_m": (0.192, 0.192, 0.083)}},
        power_w_48k=np.full(int(0.3 * SR), 0.002), events=ev_g,
    )
    obs_solid_cube = replace(obs_usd_basin, scene_bodies={"support": {"basis": "config", "shape": "solid_block", "primitives": ("Cube",), "dims_m": (0.192, 0.192, 0.083)}})
    _, _, meta_b = render_grains(obs_usd_basin, SR, 0.186)
    _, _, meta_c = render_grains(obs_solid_cube, SR, 0.186)
    # A mesh vessel is a 3 mm floor gauge, far stiffer than the 83 mm solid cube it is compared with.
    assert meta_b["grain_cutoff_hz"] > 1.5 * meta_c["grain_cutoff_hz"]


def test_undeclared_mesh_falls_back_to_cube():
    obs_mesh = CausalSceneObservation(
        "granular_flow", 0.2, int(0.2 * SR), 1, granular_submode="block_drop",
        primary_material="mineral_stone", secondary_material="steel",
        support_dims_m=(0.2, 0.2, 0.083), vessel_floor_thickness_m=0.003,
        scene_bodies={"support": {"asset": "solid_block.usda", "basis": "usda", "primitives": ("Mesh",), "dims_m": (0.2, 0.2, 0.083)}},
        power_w_48k=np.full(int(0.2 * SR), 0.01),
    )
    obs_cube = CausalSceneObservation(
        "granular_flow", 0.2, int(0.2 * SR), 1, granular_submode="block_drop",
        primary_material="mineral_stone", secondary_material="steel",
        support_dims_m=(0.2, 0.2, 0.083), vessel_floor_thickness_m=0.003,
        scene_bodies={"support": {"basis": "config", "primitives": ("Cube",), "dims_m": (0.2, 0.2, 0.083)}},
        power_w_48k=np.full(int(0.2 * SR), 0.01),
    )

    # Granular tray_roll passivity <= 1.0 & solid Mesh block retains full thickness
    _, _, m_mesh = render_grains(obs_mesh, SR, 0.186)
    _, _, m_cube = render_grains(obs_cube, SR, 0.186)
    assert m_mesh["grain_cutoff_hz"] == pytest.approx(m_cube["grain_cutoff_hz"])
