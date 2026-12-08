"""Work, contact geometry and source separation for deformable stock."""
from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.signal import welch
from scipy.stats import kurtosis

from sensetwin.sensors.audio.pbr_engine.deformation_evidence import cutting_contact, surface_properties
from sensetwin.sensors.audio.pbr_engine.distributed_contact import limit_deformation_work, sheet_gauge
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from test_physical_plan_gates import renderer


def observation(mode, material, **fields):
    power = np.full(SR, .012)
    return CausalSceneObservation("soft_deform_fracture", 1., SR, 17, soft_submode=mode,
                                 primary_material=material, power_w_48k=power, **fields)


def spectrum(y):
    hz, power = welch(y, SR, nperseg=1024)
    return np.average(hz, weights=power), hz, power


def test_many_fibre_tracks_and_damped_pore_flow(renderer):
    cloth = observation("fabric_rub","fabric",specimen_dims_m=(.14,.09,.002))
    foam = observation("open_cell_foam","open_cell_foam",flow_mod_48k=np.ones(SR))
    for obs in (cloth,foam):
        y, _ = renderer.render_mono_48k(obs)
        center, hz, power = spectrum(y)
        assert 500 < center < 2100
        assert np.sum(power[hz>3000])/power.sum() < .10
        assert np.max(power)/np.sum(power) < .12
        assert abs(kurtosis(y[2400:].astype(float))) < 1.
    quiet = replace(foam, flow_mod_48k=np.zeros(SR))
    assert not renderer.render_mono_48k(quiet)[0].any()


def test_pet_crease_decays_broadband_and_small_foam_aperture_radiates_less(renderer):
    snap = observation("polymer_crinkle", "thin_polymer_shell",
                       events=[DiscreteStrikeEvent(.25, .0005)])
    snap.power_w_48k[:] = 0.
    y = renderer.render_mono_48k(snap)[0][SR//4:]
    assert np.sum(y[round(.0035*SR):]**2) < 1.e-4*np.sum(y**2)
    psd = abs(np.fft.rfft(y[:512]))**2
    hz = np.fft.rfftfreq(512, 1/SR)
    assert psd[(hz>2000)&(hz<10000)].sum() > .75*psd.sum()
    assert psd.max() < .13*psd.sum()
    slab = observation("open_cell_foam", "open_cell_foam", flow_mod_48k=np.ones(SR))
    sphere = replace(slab, scene_bodies={"deforming_surface": {"sphere_diameter_m": .05, "pad_area_m2": .00017}})
    wide, pinched = [renderer.render_mono_48k(o)[0] for o in (slab, sphere)]
    assert -14 < 10*np.log10(np.mean(pinched**2)/np.mean(wide**2)) < -10
    assert spectrum(pinched)[0] > spectrum(wide)[0]
    # Biot viscous high-pass keeps open-cell foam free of 200-500 Hz chest/vocal rumble.
    _, hz_w, pwr_w = spectrum(wide)
    assert np.sum(pwr_w[hz_w < 500]) / np.sum(pwr_w) < 0.05


def test_sheet_gauge_and_qualitative_stock(renderer):
    paper = resolve_si_material("paper")
    thin = observation("paper_tear","paper",specimen_dims_m=(.22,.18,.00012))
    thick = replace(thin,specimen_dims_m=(.22,.18,.00022))
    assert sheet_gauge(thick,paper)/sheet_gauge(thin,paper) == pytest.approx(22/12)
    y = renderer.render_mono_48k(thin)[0]
    assert spectrum(renderer.render_mono_48k(thick)[0])[0] > spectrum(y)[0]*1.1
    props = surface_properties({"surface_description":"a thicker strap with a coarser weave"}, {}, {}, {})
    assert props["texture_scale"] > 1 and props["stock_scale"] > 1
    props = surface_properties({"surface_properties":{"thickness_m":.00031}}, {}, {}, {})
    assert props["thickness_m"] == .00031


@pytest.mark.parametrize("mode, material", [
    ("fabric_fold","fabric"),("yarn_creak","braided_rope"),("polymer_crinkle","thin_polymer_shell"),
    ("rope_snap","braided_rope"),("open_cell_foam","open_cell_foam"),("dough_roll","dough_soft"),
    ("cardboard_score","cardboard"),("velcro_rip","velcro_hook_loop"),("adhesive_peel","adhesive_tape"),
])
def test_texture_changes_timbre_and_future_work_preserves_prefix(renderer, mode, material):
    event = DiscreteStrikeEvent(.55,.001)
    obs = observation(mode,material,events=[event])
    coarse = replace(obs,scene_bodies={"deforming_surface":{"texture_scale":1.6,"stock_scale":1.7}})
    base = renderer.render_mono_48k(obs)[0]
    changed = renderer.render_mono_48k(coarse)[0]
    assert abs(np.corrcoef(base,changed)[0,1]) < .99
    k = SR//3
    changed_power = obs.power_w_48k.copy()
    changed_power[k:] *= 5.
    perturbed = replace(obs,power_w_48k=changed_power,events=[DiscreteStrikeEvent(.65,.004)])
    np.testing.assert_array_equal(base[:k], renderer.render_mono_48k(perturbed)[0][:k])


def test_blade_intersection_and_independent_touchdown():
    progress = np.array([0.,.2,.45,.7,.93,1.,1.])
    bottom = np.array([.112,.092,.070,.045,.022,.0152,.0152])
    props = {"board_top_m":.015,"cut_sections_m":[(.002,.058)],"edge_clearance_m":.0002}
    no = np.zeros(len(bottom),dtype=bool)
    samples = [{"state":{"knife_bottom_m":z}} for z in bottom]
    cut,tap = cutting_contact(progress,samples,no,props,{},0)
    assert np.flatnonzero(cut).tolist() == [2,3,4]
    assert np.flatnonzero(tap).tolist() == [5]
    near_miss = cutting_contact(progress,samples,~no,props,{},0)
    assert not np.any(near_miss)
    grip = [{"state":{},"contact":[0.,0.,z+.031]} for z in bottom]
    result = cutting_contact(progress,grip,no,dict(props,grip_to_edge_m=.031),{},0)
    np.testing.assert_array_equal(result,(cut,tap))


def test_distinct_release_and_shear_sources(renderer):
    ev = DiscreteStrikeEvent(.52,.0007)
    examples = [("wood_fan_snap","hardwood"),("polymer_crinkle","thin_polymer_shell"),
                ("wood_cleave","hardwood"),("rope_snap","braided_rope"),
                ("slice_board_sweep","dough_soft"),("crisp_fruit_slice","crisp_produce")]
    for mode, material in examples:
        obs = observation(mode,material,events=[ev])
        y = renderer.render_mono_48k(obs)[0]
        bed = renderer.render_mono_48k(replace(obs,events=[]))[0]
        k = round(SR*ev.time_s)
        np.testing.assert_array_equal(y[:k],bed[:k])
        assert np.max(abs(y[k:k+900]-bed[k:k+900])) > 4*np.sqrt(np.mean(bed**2))
        if mode == "crisp_fruit_slice":
            center,hz,p = spectrum(bed)
            assert 2200 < center < 4800 and p[(hz>1500)&(hz<5500)].sum() > .78*p.sum()
    cardboard = observation("cardboard_score","cardboard")
    assert spectrum(renderer.render_mono_48k(cardboard)[0])[0] > 1600


def test_torsion_changes_bundle_slip(renderer):
    v = np.full(SR,.03)
    axial = observation("yarn_creak","braided_rope",slip_speed_48k=v,
                        specimen_dims_m=(.06,.04,.04))
    twist = replace(axial,angular_speed_48k=v/.02)
    a,b = [renderer.render_mono_48k(o)[0] for o in (axial,twist)]
    assert abs(np.corrcoef(a,b)[0,1]) < .9


def test_archived_stock_geometry_and_scripted_descriptions():
    scene = {"title": "黄瓜连续切片", "description": "较大直径黄瓜",
             "source_sha256": {"p45_geometry.py": "archived"}}
    large = surface_properties({},scene,{},{"cut1":0.})
    ordinary = surface_properties({},dict(scene,description="中速完整动作"),{},{"cut1":0.})
    np.testing.assert_allclose(large["cut_sections_m"], np.array(ordinary["cut_sections_m"])*1.14)
    assert large["board_top_m"] == .015
    # Release coordinates include air below the seated banana's first seam.
    fruit = surface_properties({},dict(scene,title="香蕉切片",description="硬质浅色砧板"),
                               {},{"cut":0., "sweep":0.})
    lo, hi = fruit["cut_sections_m"][0]
    assert .012 < lo < hi < .046 and fruit["board_material"] == "plastic_hard_1"
    coarse = surface_properties({},dict(scene,description="粗糙工作板表面"),{},{})
    assert coarse["texture_scale"] > 1.
    strap = surface_properties({},dict(scene,title="三段魔术贴"),{},{"front_m":0.})
    assert len(strap["fastener_intervals_m"]) == 3


def test_free_fold_keeps_work_when_fixture_damping_changes(renderer):
    fold = observation("fabric_fold","fabric")
    first = renderer.render_mono_48k(fold)[0]
    fixed = renderer.render_mono_48k(replace(fold, contact_kd=1000.))[0]
    np.testing.assert_array_equal(first, fixed)


def test_prefix_work_budget():
    obs = observation("paper_tear","paper")
    y = np.ones(SR,dtype=np.float32)
    obs.power_w_48k[:1000] = 0.
    out = limit_deformation_work(y,obs,SR,GLOBAL_MIC_GAIN)
    assert not np.any(out[:1000])
    energy = 4*math.pi*np.cumsum(out.astype(float)**2)/(SR*AIR_IMPEDANCE*GLOBAL_MIC_GAIN**2)
    assert np.max(energy-np.cumsum(obs.power_w_48k)/SR) < 1.e-12
