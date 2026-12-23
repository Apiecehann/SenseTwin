from dataclasses import replace
import json

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.distributed_contact import (
    film_drain, render_grains,
)
from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
    apply_scene_geometry, scene_bodies,
)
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
