from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.signal import resample_poly

from sensetwin.sensors.audio.pbr_engine.distributed_contact import asperity_excitation, film_drain, patch_excitation, render_grains
from sensetwin.sensors.audio.pbr_engine.evidence_geometry import apply_scene_geometry, scene_bodies
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.physics.strike import (
    resolve_strike_kinematics,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    cantilever_bank,
)
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from physical_fixtures import renderer
from audio_metrics import check_delivery


def observation(kind, **fields):
    return CausalSceneObservation(kind, 1., SR, 14, **fields)


def _strike_events():
    """Work-authored strikes, one of them carrying a measured speed."""
    events = [DiscreteStrikeEvent(.1, .001), DiscreteStrikeEvent(.1, .004),
              DiscreteStrikeEvent(.1, .001, .5)]
    resolve_strike_kinematics(
        observation("joint_lugre_and_seal", mass_kg=.2,
                    secondary_is_static=True, events=events))
    return events


def test_strike_kinematics_prefers_measured_speed():
    assert [e.v_impact_m_s for e in _strike_events()] == pytest.approx(
        [.1, .2, .5])


def test_strike_kinematics_scales_duration_with_work():
    events = _strike_events()
    assert events[1].tau_c_s / events[0].tau_c_s == pytest.approx(2 ** -.2)


def test_driver_samples_fill_event_kinematics(tmp_path):
    path = tmp_path/"meter.npz"
    times = np.arange(30)/30
    energy = np.zeros(30)
    energy[5:7] = [.003, .006]
    speed = np.zeros(30)
    speed[5] = .47
    contact = np.zeros(30)
    contact[5] = .00017
    np.savez(path, times=times, event_energy_j=energy, power_w=np.zeros(30),
             v_impact_m_s=speed, contact_tau_s=contact)
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"scene": {
        "specimen": {"shape": "solid_block", "spawn": {}},
        "support": {"shape": "solid_block", "spawn": {}},
    }}))
    row = {"driver": path, "scene_channels": [["deform", ["paper"]]],
           "evidence_files": {"config_json": config}}
    obs = extract_scene_observation(
        row, {"canonical": tmp_path, "contacts": tmp_path}, 1.)
    assert [e.energy_j for e in obs.events] == pytest.approx(energy[5:7])
    first, second = obs.events
    assert (first.v_impact_m_s, first.tau_c_s) == pytest.approx((.47, .00017))
    assert second.v_impact_m_s > 0 and second.tau_c_s > 0


def _cantilever(span, dashpot):
    material = resolve_si_material("steel")
    return cantilever_bank(material, (span, .02, .002), span,
                           material.density_kg_m3*span*.02*.002, dashpot)


def test_cantilever_modes_scale_with_span():
    short, long = _cantilever(.1, 0), _cantilever(.2, 0)
    np.testing.assert_allclose(short.frequency_hz[:3],
                               4*long.frequency_hz[:3])
    assert short.frequency_hz[1]/short.frequency_hz[0] == pytest.approx(
        6.267, rel=.002)


def test_cantilever_dashpot_shortens_rt60():
    damped = _cantilever(.1, 4)
    assert np.all(damped.rt60_s < _cantilever(.1, 0).rt60_s)


def _grain_contact_obs(radius, mass, tmp_path):
    """A single grain event on a bead of the given radius and mass."""
    scene = {"bead_00": {"shape": "solid_sphere",
                        "spawn": {"radius": radius,
                                  "mass_props": {"mass": mass}}},
             "support": {"shape": "solid_block",
                        "spawn": {"size": [.18, .12, .006],
                                  "material": "hardwood"}}}
    obs = observation("granular_flow", primary_material="bean_grain",
                      power_w_48k=np.full(SR, .01),
                      events=[DiscreteStrikeEvent(.1, .0003, .3,
                                                  event_role="grain")])
    apply_scene_geometry(obs, scene_bodies(scene, tmp_path), {}, {})
    return obs


def test_grain_contact_time_scales_with_grain_mass(tmp_path):
    bed, grain, base = render_grains(
        _grain_contact_obs(.005, .0004, tmp_path), SR, GLOBAL_MIC_GAIN)
    heavy_bed, heavy_grain, heavy = render_grains(
        _grain_contact_obs(.005, .0016, tmp_path), SR, GLOBAL_MIC_GAIN)
    assert heavy["grain_contact_s"]/base["grain_contact_s"] == pytest.approx(
        4 ** .4)
    assert not np.array_equal(heavy_bed, bed)
    assert not np.array_equal(heavy_grain, grain)


def test_grain_contact_time_shortens_with_grain_radius(tmp_path):
    base = render_grains(_grain_contact_obs(.005, .0004, tmp_path), SR,
                         GLOBAL_MIC_GAIN)[2]
    wide = render_grains(_grain_contact_obs(.01, .0004, tmp_path), SR,
                         GLOBAL_MIC_GAIN)[2]
    assert wide["grain_contact_s"] < base["grain_contact_s"]


def _heavy_oil_obs():
    """A heavy-oil film driven only during the middle half of the second."""
    power = np.zeros(SR)
    power[SR//4:3*SR//4] = .12
    return observation("fluid_basin_stir", primary_material="heavy_oil",
                       viscosity_cst=200., specimen_dims_m=(.12, .12, .007),
                       power_w_48k=power)


def test_film_drain_waits_for_power():
    obs = _heavy_oil_obs()
    signal, drops = film_drain(obs, SR)
    assert not signal[:SR//4].any()
    assert np.isfinite(signal).all() and drops > 0
    still = film_drain(replace(obs, power_w_48k=0*obs.power_w_48k), SR)[0]
    assert not still.any()


def test_film_drain_responds_to_viscosity():
    obs = _heavy_oil_obs()
    signal, _ = film_drain(obs, SR)
    thin = film_drain(replace(obs, viscosity_cst=2), SR)[0]
    assert not np.array_equal(signal, thin)


def test_scene_geometry_separates_impact_from_travel(tmp_path):
    scene = {"specimen": {"spawn": {"radius": .03,
                                    "mass_props": {"mass": .1}}},
             "support": {"spawn": {"size": [.26, .45, .02],
                                   "material": "stone"}},
             "target": {"spawn": {"size": [.05, .04, .03],
                                  "material": "wood",
                                  "mass_props": {"mass": .08}}}}
    obs = observation(
        "solid_sphere_roll_collide",
        events=[DiscreteStrikeEvent(.5, .01, event_role="target_hit")])
    apply_scene_geometry(
        obs, scene_bodies(scene, tmp_path),
        {"*/AudioSupport/*": {"mu": .56, "kd": 576},
         "*/AudioTarget/*": {"kd": 90}}, {})
    assert obs.secondary_dims_m == (.05, .04, .03)
    assert obs.target_mass_kg == .08
    assert obs.secondary_material == "wood_medium"
    assert obs.slide_surface_material == "mineral_stone"
    assert obs.slide_dims_m == (.26, .45, .02)
    assert obs.contact_mu == .56
    assert obs.events[0].contact_kd == 90


def _fluid_globals_respond(controls, first, changed):
    """Slosh exports cup globals that grow with the authored contact."""
    assert controls[0] == controls[1]
    assert all(0 < b < a for a, b in zip(controls[0], controls[2]))


def _soft_body_responds(controls, first, changed):
    """A stiffer authored contact moves the soft-body signal."""
    assert np.isfinite(changed).all()
    assert np.linalg.norm(first - changed) > .01*np.linalg.norm(first)


@pytest.mark.parametrize("kind, material, responds", [
    ("planar_guided_slide", "fabric", _soft_body_responds),
    ("soft_deform_fracture", "fabric", _soft_body_responds),
    ("fluid_basin_stir", "water", _fluid_globals_respond),
], ids=["planar-slide", "soft-fracture", "fluid-stir"])
def test_render_responds_to_authored_contact_interface(
        renderer, monkeypatch, tmp_path, kind, material, responds):
    power = np.zeros(SR)
    power[SR//4:3*SR//4] = .02
    scene = {"specimen": {"spawn": {"size": [.08, .04, .01],
                                    "mass_props": {"mass": .13}}},
             "support": {"spawn": {"size": [.16, .12, .012],
                                   "material": "hardwood"}}}
    bodies = scene_bodies(scene, tmp_path)
    controls = []

    def capture(**kwargs):
        controls.append((kwargs["cup_q"], kwargs["cup_mix"]))
        return np.zeros(SR)

    monkeypatch.setattr(renderer, "_call_fluid_c", capture)

    def run(mu, kd):
        obs = observation(kind, primary_material=material,
                          fluid_submode="slosh", soft_submode="fabric_rub",
                          power_w_48k=power,
                          load_n_48k=(power > 0).astype(float),
                          slip_speed_48k=2*power, travel_speed_48k=2*power)
        apply_scene_geometry(obs, bodies,
                             {"*/AudioSupport/*": {"mu": mu, "kd": kd}}, {})
        return renderer.render_stream_window(obs)[0]

    first, repeat = run(.35, 320), run(.35, 320)
    changed = run(.56, 576)
    np.testing.assert_array_equal(first, repeat)
    responds(controls, first, changed)


def test_film_drain_without_power_returns_silence():
    obs = observation("fluid_basin_stir", fluid_submode="viscous_lift")
    signal, count = film_drain(obs, SR)
    assert signal.shape == (SR,)
    assert not signal.any()
    assert count == 0


_RELEASE_CASES = [
    ("joint_lugre_and_seal", "spring_latch", "copper_spring", "steel",
     "release"),
    ("joint_lugre_and_seal", "cork_bottle", "cork", "glass", "cork_pop"),
    ("soft_deform_fracture", "porcelain_crush", "porcelain", "hardwood",
     "release"),
]
_RELEASE_IDS = ["spring-latch", "cork-bottle", "porcelain-crush"]


def _release_obs(case):
    kind, mode, source, wall, role = case
    event = DiscreteStrikeEvent(.1, .0015, event_role=role)
    return observation(kind, primary_material=source, secondary_material=wall,
                       soft_submode=mode, joint_submode=mode, events=[event],
                       contact_kd=320, support_dims_m=(.14, .10, .006))


@pytest.mark.parametrize("case", _RELEASE_CASES, ids=_RELEASE_IDS)
def test_release_onset_is_causal(renderer, case):
    obs = _release_obs(case)
    signal, _ = renderer.render_stream_window(obs)
    event = obs.events[0]
    assert not signal[:round(event.time_s*SR)].any()
    assert np.isfinite(signal).all()


@pytest.mark.parametrize("case", _RELEASE_CASES, ids=_RELEASE_IDS)
def test_release_spectrum_is_broadband(renderer, case):
    signal, _ = renderer.render_stream_window(_release_obs(case))
    spectrum = abs(np.fft.rfft(signal))**2
    peak = spectrum.argmax()
    assert 0 < spectrum.sum()
    assert spectrum[max(0, peak - 120):peak + 121].sum() < .65*spectrum.sum()


@pytest.mark.parametrize("case", _RELEASE_CASES, ids=_RELEASE_IDS)
def test_release_responds_to_support_geometry(renderer, case):
    obs = _release_obs(case)
    signal, _ = renderer.render_stream_window(obs)
    changed, _ = renderer.render_stream_window(
        replace(obs, support_dims_m=(.18, .10, .006)))
    assert not np.array_equal(signal, changed)


def _template_scene():
    return {"specimen": {"shape": "solid_block",
                         "spawn": {"size": [.04, .03, .02],
                                   "mass_props": {"mass": .09}}},
            "support": {"shape": "solid_block",
                        "spawn": {"size": [.24, .18, .008]}},
            "bead_00": {"shape": "solid_sphere",
                        "spawn": {"radius": .004,
                                  "mass_props": {"mass": .0003}}}}


def _extract_variant(tmp_path, variant):
    return extract_scene_observation(
        {"variant": variant, "driver": tmp_path/"meter.npz",
         "evidence_dir": tmp_path,
         "scene_channels": [["granular", ["ceramic bead", "tray"]]]},
        {"canonical": tmp_path, "contacts": tmp_path}, 1.)


def _template_and_protocol(tmp_path):
    """An A template carrying a scene, plus a B protocol without one."""
    scene = _template_scene()
    (tmp_path/"A_config.json").write_text(json.dumps(
        {"scene": scene,
         "contact_materials": {"*/AudioSupport/*": {"mu": .31}}}))
    (tmp_path/"B_protocol.json").write_text(json.dumps(
        {"contact_materials": {"*/AudioSupport/*": {"mu": .56}}}))
    times = np.arange(30)/30
    np.savez(tmp_path/"meter.npz", times=times, event_energy_j=np.zeros(30),
             power_w=np.full(30, .001))
    return scene


def test_variant_inherits_template_bodies(tmp_path):
    scene = _template_and_protocol(tmp_path)
    a, b = _extract_variant(tmp_path, "A"), _extract_variant(tmp_path, "B")
    assert b.scene_bodies == a.scene_bodies
    assert b.specimen_dims_m == (.04, .03, .02)
    assert b.support_dims_m == (.24, .18, .008)
    assert b.mass_kg == .09
    assert b.grain_mass_kg == .0003
    scene["specimen"]["spawn"]["mass_props"]["mass"] = .12
    (tmp_path/"B_config.json").write_text(json.dumps({"scene": scene}))
    assert _extract_variant(tmp_path, "B").mass_kg == .12


def test_variant_protocol_overrides_template_contact_mu(tmp_path):
    _template_and_protocol(tmp_path)
    a, b = _extract_variant(tmp_path, "A"), _extract_variant(tmp_path, "B")
    assert (a.contact_mu, b.contact_mu) == (.31, .56)


def test_release_pitch_ignores_assembly_mass(renderer, tmp_path):
    driver = tmp_path/"meter.npz"
    t = np.arange(30)/30
    np.savez(driver, times=t, power_w=np.where(t < .2, .004, 0),
             event_energy_j=np.zeros(30))
    config = tmp_path/"config.json"
    config.write_text(json.dumps(
        {"scene": {"mechanism": {"shape": "solid_block",
                                 "spawn": {"size": [.13, .23, .074],
                                           "mass_props": {"mass": 1.}},
                                 "fixture": {"shape": "solid_block",
                                             "spawn": {"size": [.001, .001,
                                                                .001]}}}}}))
    proto = tmp_path/"protocol.json"
    proto.write_text(json.dumps({"beam_dims_m": [.14, .032, .0012],
                                 "beam_damping_ns_m": .03}))
    obs = extract_scene_observation(
        {"driver": driver,
         "scene_channels": [["joint", ["steel beam", "clamp"]]],
         "evidence_files": {"config_json": config,
                            "protocol_json": proto}},
        {"canonical": tmp_path, "contacts": tmp_path}, 1.)
    obs.events = [DiscreteStrikeEvent(.12, .0282)]
    y, meta = renderer.render_stream_window(obs)
    assert not np.any(y[:int(.12*SR)])
    assert meta["modes_hz"][0] == pytest.approx(50.08, rel=.01)
    assert meta["modes_hz"][1]/meta["modes_hz"][0] == pytest.approx(
        6.267, rel=.002)
    spec = abs(np.fft.rfft(y))**2
    freqs = np.fft.rfftfreq(len(y), 1/SR)
    band = abs(freqs - freqs[spec.argmax()]) <= 120
    assert spec[band].sum()/spec.sum() < .60
    playback = GLOBAL_MIC_GAIN * y
    assert np.mean(playback**2) > .0001
    assert check_delivery(y, tmp_path) > 0


def _slow_slide_speed():
    speed = np.full(SR, .05)
    speed[:SR//8] = 0
    return speed


def test_patch_excitation_is_dense_at_slow_speed():
    speed = _slow_slide_speed()
    whole = patch_excitation(speed, .0002, .04, SR, 72)
    dense = whole[SR//8:]
    sparse = asperity_excitation(speed, .0002, SR, 72)[SR//8:]
    assert not whole[:SR//8].any()
    assert np.mean(dense**4)/np.mean(dense**2)**2 < 6
    assert np.mean(sparse**4)/np.mean(sparse**2)**2 > 20


def test_patch_excitation_preserves_unit_power():
    speed = _slow_slide_speed()
    dense = patch_excitation(speed, .0002, .04, SR, 72)[SR//8:]
    assert np.mean(dense**2) == pytest.approx(1., abs=.05)


def test_seated_joint_radiates_sub_milliwatt_work(renderer,monkeypatch):
    monkeypatch.setattr(renderer,"_call_lugre_c",lambda **kw:np.zeros(SR))
    work = np.zeros(SR)
    work[SR//4:3*SR//4] = .00032
    obs = observation("joint_lugre_and_seal",joint_submode="hinge",mass_kg=2.,
                      primary_material="lubricated_hinge_bearing",secondary_material="steel",
                      specimen_dims_m=(.433,.469,.412),support_dims_m=(.14,.14,.006),
                      slip_speed_48k=work/(.35*2*9.81),load_n_48k=np.where(work>0,2*9.81,0))
    signal,_ = renderer.render_stream_window(obs)
    assert not signal[:SR//4].any()
    rms = np.sqrt(np.mean(signal[SR//4:3*SR//4]**2))
    assert np.isfinite(signal).all()
    assert rms > 0.0 and GLOBAL_MIC_GAIN * np.max(abs(signal)) <= 1.0


def test_film_drain_scales_with_plate_footprint():
    power = np.zeros(SR)
    power[SR//8:SR//2] = .12
    obs = observation("fluid_basin_stir", primary_material="heavy_oil",
                      mass_kg=.08, viscosity_cst=200.,
                      specimen_dims_m=(.035, .035, .015),
                      vessel_height_m=.083, power_w_48k=power)
    small, n_small = film_drain(obs, SR)
    large, n_large = film_drain(
        replace(obs, specimen_dims_m=(.07, .07, .015)), SR)
    assert np.isfinite(large).all() and 0 < n_small < n_large
    assert np.any(large[SR//2:])
    assert not np.array_equal(large, small)


def _spatula_obs(tmp_path):
    """A steel spatula dragged over a hardwood board at a steady load."""
    speed = np.full(SR, .05)
    obs = observation("planar_guided_slide", primary_material="steel",
                      secondary_material="hardwood", slip_speed_48k=speed,
                      load_n_48k=np.full(SR, .2), slide_submode="spatula")
    scene = {"specimen": {"spawn": {"size": [.12, .04, .002],
                                    "mass_props": {"mass": .08}}},
             "support": {"spawn": {"size": [.24, .16, .012]}}}
    apply_scene_geometry(obs, scene_bodies(scene, tmp_path), {}, {})
    return obs


def test_scrape_energy_tracks_sliding_load(renderer, tmp_path):
    obs = _spatula_obs(tmp_path)
    blade, _ = renderer.render_stream_window(obs)
    quiet, _ = renderer.render_stream_window(
        replace(obs, load_n_48k=obs.load_n_48k/4))
    assert np.linalg.norm(blade) == pytest.approx(
        2*np.linalg.norm(quiet), rel=.03)
    assert np.sqrt(np.mean(blade**2)) > .001


def test_tooth_strike_energy_stays_at_onset(renderer, tmp_path):
    ridge = replace(_spatula_obs(tmp_path), slide_submode="ridged_scrape")
    bed, _ = renderer.render_stream_window(ridge)
    click, _ = renderer.render_stream_window(
        replace(ridge, events=[DiscreteStrikeEvent(.5, .0003, .1, .0002)]))
    residual = click - bed
    assert not residual[:SR//2].any()
    early = residual[SR//2:SR//2+SR//20]
    assert np.dot(early, early) > .9*np.dot(residual, residual) > 0


def test_grain_synthesis_stays_linear_before_delivery(renderer, monkeypatch):
    obs = observation("granular_flow",granular_submode="shake_pour")
    drive = np.zeros(SR)
    drive[SR//4:SR//2] = .2
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.granular.render_grains",
        lambda *_:(drive,np.zeros(SR),{}),
    )
    quiet,_ = renderer.render_stream_window(obs)
    np.testing.assert_array_equal(quiet, drive.astype(np.float32))
    drive[SR//3:SR//2] = 3.
    hot,_ = renderer.render_stream_window(obs)
    np.testing.assert_array_equal(hot, drive.astype(np.float32))
