"""Work, contact geometry and source separation for deformable stock."""
from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.signal import welch
from scipy.stats import kurtosis

from sensetwin.sensors.audio.pbr_engine.deformation_evidence import cutting_contact, surface_properties
from sensetwin.sensors.audio.pbr_engine.distributed_contact import sheet_gauge
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    PressureBudgetMixin,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from physical_fixtures import renderer


def observation(mode, material, **fields):
    power = np.full(SR, .012)
    return CausalSceneObservation("soft_deform_fracture", 1., SR, 17, soft_submode=mode,
                                 primary_material=material, power_w_48k=power, **fields)


def spectrum(y):
    hz, power = welch(y, SR, nperseg=1024)
    return np.average(hz, weights=power), hz, power


def _fabric_sheet():
    return observation("fabric_rub", "fabric",
                       specimen_dims_m=(.14, .09, .002))


def _open_cell_foam():
    return observation("open_cell_foam", "open_cell_foam",
                       flow_mod_48k=np.ones(SR))


@pytest.mark.parametrize("surface", [_fabric_sheet, _open_cell_foam],
                         ids=["fabric-rub", "open-cell-foam"])
def test_soft_deform_bed_radiates_diffusely(renderer, surface):
    y, _ = renderer.render_stream_window(surface())
    center, hz, power = spectrum(y)
    assert 500 < center < 2100
    assert np.sum(power[hz > 3000])/power.sum() < .10
    assert np.max(power)/np.sum(power) < .12
    assert abs(kurtosis(y[2400:].astype(float))) < 1.


def test_open_cell_foam_without_flow_is_silent(renderer):
    quiet = replace(_open_cell_foam(), flow_mod_48k=np.zeros(SR))
    assert not renderer.render_stream_window(quiet)[0].any()


def test_polymer_crinkle_is_a_brief_broadband_snap(renderer):
    snap = observation("polymer_crinkle", "thin_polymer_shell",
                       events=[DiscreteStrikeEvent(.25, .0005)])
    snap.power_w_48k[:] = 0.
    y = renderer.render_stream_window(snap)[0][SR//4:]
    assert np.sum(y[round(.0035*SR):]**2) < 1.e-4*np.sum(y**2)
    psd = abs(np.fft.rfft(y[:512]))**2
    hz = np.fft.rfftfreq(512, 1/SR)
    assert psd[(hz > 2000) & (hz < 10000)].sum() > .75*psd.sum()
    assert psd.max() < .13*psd.sum()


def test_foam_aperture_lowers_radiation(renderer):
    wide = renderer.render_stream_window(_open_cell_foam())[0]
    pinched = renderer.render_stream_window(
        replace(_open_cell_foam(), scene_bodies={"deforming_surface": {
            "sphere_diameter_m": .05, "pad_area_m2": .00017}}))[0]
    assert -14 < 10*np.log10(np.mean(pinched**2)/np.mean(wide**2)) < -10
    assert spectrum(pinched)[0] > spectrum(wide)[0]


def test_open_cell_foam_high_passes_its_flow(renderer):
    wide = renderer.render_stream_window(_open_cell_foam())[0]
    _, hz_w, pwr_w = spectrum(wide)
    assert np.sum(pwr_w[hz_w < 500])/np.sum(pwr_w) < 0.05


def test_sheet_gauge_scales_with_thickness(renderer):
    paper = resolve_si_material("paper")
    thin = observation("paper_tear", "paper",
                       specimen_dims_m=(.22, .18, .00012))
    thick = replace(thin, specimen_dims_m=(.22, .18, .00022))
    ratio = sheet_gauge(thick, paper)/sheet_gauge(thin, paper)
    assert ratio == pytest.approx(22/12)
    thin_y = renderer.render_stream_window(thin)[0]
    thick_y = renderer.render_stream_window(thick)[0]
    assert spectrum(thick_y)[0] > spectrum(thin_y)[0]*1.1


def test_surface_properties_read_coarse_weave():
    props = surface_properties(
        {"surface_description": "a thicker strap with a coarser weave"},
        {}, {}, {})
    assert props["texture_scale"] > 1 and props["stock_scale"] > 1


def test_surface_properties_honour_stated_thickness():
    props = surface_properties(
        {"surface_properties": {"thickness_m": .00031}}, {}, {}, {})
    assert props["thickness_m"] == .00031


_TEXTURE_CASES = [
    ("fabric_fold", "fabric"), ("yarn_creak", "braided_rope"),
    ("polymer_crinkle", "thin_polymer_shell"), ("rope_snap", "braided_rope"),
    ("open_cell_foam", "open_cell_foam"), ("dough_roll", "dough_soft"),
    ("cardboard_score", "cardboard"), ("velcro_rip", "velcro_hook_loop"),
    ("adhesive_peel", "adhesive_tape"),
]
_TEXTURE_IDS = ["fabric-fold", "yarn-creak", "polymer-crinkle", "rope-snap",
                "open-cell-foam", "dough-roll", "cardboard-score",
                "velcro-rip", "adhesive-peel"]


def _textured_pair(mode, material):
    """The authored deformation and the same one under a coarse texture."""
    geometry = ({"specimen_dims_m": (.20, .10, .00008)}
                if mode == "adhesive_peel" else {})
    obs = observation(mode, material,
                      events=[DiscreteStrikeEvent(.55, .001)], **geometry)
    coarse = replace(obs, scene_bodies={"deforming_surface": {
        "texture_scale": 1.6, "stock_scale": 1.7}})
    return obs, coarse


@pytest.mark.parametrize("mode, material", _TEXTURE_CASES, ids=_TEXTURE_IDS)
def test_coarse_texture_alters_the_timbre(renderer, mode, material):
    obs, coarse = _textured_pair(mode, material)
    base = renderer.render_stream_window(obs)[0]
    changed = renderer.render_stream_window(coarse)[0]
    assert abs(np.corrcoef(base, changed)[0, 1]) < .99


@pytest.mark.parametrize("mode, material", _TEXTURE_CASES, ids=_TEXTURE_IDS)
def test_future_work_keeps_the_rendered_prefix(renderer, mode, material):
    obs, _ = _textured_pair(mode, material)
    base = renderer.render_stream_window(obs)[0]
    k = SR//3
    changed_power = obs.power_w_48k.copy()
    changed_power[k:] *= 5.
    perturbed = replace(obs, power_w_48k=changed_power,
                        events=[DiscreteStrikeEvent(.65, .004)])
    np.testing.assert_array_equal(
        base[:k], renderer.render_stream_window(perturbed)[0][:k])


_PROGRESS = np.array([0., .2, .45, .7, .93, 1., 1.])
_BOTTOM = np.array([.112, .092, .070, .045, .022, .0152, .0152])
_CUT_PROPS = {"board_top_m": .015, "cut_sections_m": [(.002, .058)],
              "edge_clearance_m": .0002}


def _blade_scan():
    """Blade bottom heights sampled as the blade descends through the stock."""
    return [{"state": {"knife_bottom_m": z}} for z in _BOTTOM]


def _blade_contact():
    """Intersection and touchdown flags for the descended blade."""
    no = np.zeros(len(_BOTTOM), dtype=bool)
    return cutting_contact(_PROGRESS, _blade_scan(), no, _CUT_PROPS, {}, 0)


def test_cutting_contact_separates_cut_from_touchdown():
    cut, tap = _blade_contact()
    assert np.flatnonzero(cut).tolist() == [2, 3, 4]
    assert np.flatnonzero(tap).tolist() == [5]


def test_cutting_contact_ignores_inhibited_samples():
    inhibited = np.ones(len(_BOTTOM), dtype=bool)
    cut, tap = cutting_contact(_PROGRESS, _blade_scan(), inhibited,
                               _CUT_PROPS, {}, 0)
    assert not np.any(cut)
    assert not np.any(tap)


def test_grip_pose_matches_the_blade_path():
    no = np.zeros(len(_BOTTOM), dtype=bool)
    grip = [{"state": {}, "contact": [0., 0., z + .031]} for z in _BOTTOM]
    result = cutting_contact(_PROGRESS, grip, no,
                             dict(_CUT_PROPS, grip_to_edge_m=.031), {}, 0)
    np.testing.assert_array_equal(result, _blade_contact())


_RELEASE_SOURCES = [
    ("wood_fan_snap", "hardwood"), ("polymer_crinkle", "thin_polymer_shell"),
    ("wood_cleave", "hardwood"), ("rope_snap", "braided_rope"),
    ("slice_board_sweep", "dough_soft"),
    ("crisp_fruit_slice", "crisp_produce"),
]
_RELEASE_IDS = ["wood-fan-snap", "polymer-crinkle", "wood-cleave",
                "rope-snap", "slice-board-sweep", "crisp-fruit-slice"]


@pytest.mark.parametrize("mode, material", _RELEASE_SOURCES,
                         ids=_RELEASE_IDS)
def test_release_event_adds_energy_at_onset(renderer, mode, material):
    event = DiscreteStrikeEvent(.52, .0007)
    obs = observation(mode, material, events=[event])
    y = renderer.render_stream_window(obs)[0]
    bed = renderer.render_stream_window(replace(obs, events=[]))[0]
    k = round(SR*event.time_s)
    np.testing.assert_array_equal(y[:k], bed[:k])
    assert np.max(abs(y[k:k+900] - bed[k:k+900])) > 4*np.sqrt(np.mean(bed**2))


def test_crisp_slice_bed_is_brightly_banded(renderer):
    obs = observation("crisp_fruit_slice", "crisp_produce",
                      events=[DiscreteStrikeEvent(.52, .0007)])
    bed = renderer.render_stream_window(replace(obs, events=[]))[0]
    center, hz, power = spectrum(bed)
    assert 2200 < center < 4800
    assert power[(hz > 1500) & (hz < 5500)].sum() > .78*power.sum()


def test_cardboard_score_bed_is_bright(renderer):
    cardboard = observation("cardboard_score", "cardboard")
    assert spectrum(renderer.render_stream_window(cardboard)[0])[0] > 1600


def test_torsion_changes_yarn_creak(renderer):
    v = np.full(SR, .03)
    axial = observation("yarn_creak", "braided_rope", slip_speed_48k=v,
                        specimen_dims_m=(.06, .04, .04))
    twist = replace(axial, angular_speed_48k=v/.02)
    a, b = [renderer.render_stream_window(o)[0] for o in (axial, twist)]
    assert abs(np.corrcoef(a, b)[0, 1]) < .9


_ARCHIVED = {"source_sha256": {"p45_geometry.py": "archived"}}


def test_surface_properties_scale_the_cut_with_stock():
    scene = dict(_ARCHIVED, title="黄瓜连续切片", description="较大直径黄瓜")
    large = surface_properties({}, scene, {}, {"cut1": 0.})
    ordinary = surface_properties(
        {}, dict(scene, description="中速完整动作"), {}, {"cut1": 0.})
    np.testing.assert_allclose(
        large["cut_sections_m"],
        np.array(ordinary["cut_sections_m"])*1.14)
    assert large["board_top_m"] == .015


def test_surface_properties_place_the_banana_release():
    scene = dict(_ARCHIVED, title="香蕉切片", description="硬质浅色砧板")
    fruit = surface_properties({}, scene, {}, {"cut": 0., "sweep": 0.})
    lo, hi = fruit["cut_sections_m"][0]
    assert .012 < lo < hi < .046
    assert fruit["board_material"] == "plastic_hard_1"


def test_surface_properties_raise_texture_for_coarse():
    scene = dict(_ARCHIVED, title="黄瓜连续切片", description="粗糙工作板表面")
    coarse = surface_properties({}, scene, {}, {})
    assert coarse["texture_scale"] > 1.


def test_surface_properties_count_fastener_panels():
    scene = dict(_ARCHIVED, title="三段魔术贴")
    strap = surface_properties({}, scene, {}, {"front_m": 0.})
    assert len(strap["fastener_intervals_m"]) == 3


def test_free_fold_ignores_fixture_damping(renderer):
    fold = observation("fabric_fold", "fabric")
    first = renderer.render_stream_window(fold)[0]
    fixed = renderer.render_stream_window(replace(fold, contact_kd=1000.))[0]
    np.testing.assert_array_equal(first, fixed)


def test_deformation_work_is_an_independent_observation():
    obs = observation("paper_tear", "paper")
    y = np.ones(SR, dtype=np.float32)
    obs.power_w_48k[:1000] = 0.
    out, meta = PressureBudgetMixin()._finalize_pressure(y, obs)
    np.testing.assert_array_equal(out, y)
    audit = meta["pressure_budget"]
    assert audit["source_reference_energy_j"] == pytest.approx(
        4 * math.pi / AIR_IMPEDANCE)
    assert audit["credited_work_j"] == pytest.approx(
        obs.power_w_48k.sum() / SR)
