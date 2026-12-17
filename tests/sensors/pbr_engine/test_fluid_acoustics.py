"""Fluid routing, radiation and prefix tests independent of the release mirrors."""
from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.signal import welch

from sensetwin.sensors.audio.pbr_engine.distributed_contact import air_column_noise, film_drain
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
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
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from sensetwin.sensors.audio.pbr_engine.release_materials import material_hints
from fixtures import ENGINE_DIR, ROOT
from physical_fixtures import renderer


def driver(tmp_path, description, *, impact=True, wet=True, aerial=False, visc=None):
    times = np.arange(48)/24
    power = np.where((times >= .25) & (times < 1.25), .062, 0.)
    energy = np.zeros_like(times)
    if impact and not aerial:
        energy[6] = .0015
    basin = "egg" in description
    channels = [("impact", ("object", "basin") if basin else ("liquid", "receiver"))]
    if wet:
        channels.insert(0, ("fluid", ("liquid", "receiver")))
    if aerial or not wet:
        power[:] = 0.
    path = tmp_path/"drive.npz"
    np.savez(path, times=times, event_energy_j=energy, power_w=power)
    row = dict(driver=str(path), scene_channels=channels, material_hints=material_hints(description))
    if visc:
        row["kinematic_viscosity_m2_s"] = visc*1e-6
    return row, dict(canonical=tmp_path, contacts=tmp_path)


def spectrum(y):
    f, density = welch(y.astype(float), SR, nperseg=2048)
    return f @ density / density.sum(), density[f > 2000].sum()/density.sum()


@pytest.fixture
def native_renderer(renderer):
    library = next((p for p in (ROOT/"build/libsdt_pbr_fluid.so", ROOT/".pytest_cache/native66/pbr.dll")
                    if p.is_file()), None)
    if library is None:
        pytest.skip("SDT binary required for the native PCM comparison")
    return PBRPhysicalRenderer(renderer.lib, library)


@pytest.mark.parametrize(
    "tool, submode",
    [
        ("A ceramic spoon in coffee", "stir"),
        ("A silicone spatula in milk", "stir"),
        ("A silicone turner in water", "surface_slap"),
        ("An egg in a basin of water", "object_drop"),
        ("A ceramic dish in oil", "viscous_lift"),
    ],
    ids=["spoon-in-coffee", "spatula-in-milk", "turner-in-water",
         "egg-in-basin", "dish-in-oil"],
)
def test_immersed_tool_contact_requires_delivered_work(
        tmp_path, tool, submode):
    row, resources = driver(tmp_path, tool)
    obs = extract_scene_observation(row, resources, 2.)
    assert obs.fluid_submode == submode
    assert not obs.verified_non_contact
    assert extract_scene_observation(row, resources, .15).verified_non_contact
    empty, resources = driver(tmp_path, tool, aerial=True)
    assert extract_scene_observation(empty, resources, 2.).verified_non_contact


def _egg_drop(tmp_path, *, wet=True):
    row, roots = driver(tmp_path, "An egg in a basin of water", wet=wet)
    return extract_scene_observation(row, roots, 2.)


def test_wet_drop_splits_work_across_slap_and_floor(tmp_path, renderer):
    wet = _egg_drop(tmp_path)
    entry, floor = wet.events
    roles = (entry.event_role, floor.event_role)
    assert roles == ("water_slap", "submerged_floor")
    assert entry.time_s < floor.time_s
    assert entry.energy_j + floor.energy_j == pytest.approx(.0015)
    assert wet.source_body_material == "eggshell"
    bottom = np.zeros(wet.n_samples)
    renderer._mix_fluid_discrete_events(replace(wet, events=[floor]), bottom)
    assert np.max(abs(bottom)) > 1e-4


def test_dry_drop_uses_shell_on_ceramic(tmp_path, renderer):
    dry = _egg_drop(tmp_path, wet=False)
    materials = (dry.primary_material, dry.secondary_material)
    assert materials == ("eggshell", "ceramic")
    sound, _ = renderer.render_stream_window(dry)
    assert np.max(abs(sound)) > .02


def test_turner_slap_precedes_drips(tmp_path):
    row, roots = driver(tmp_path, "A silicone turner in water")
    blade = extract_scene_observation(row, roots, 2.)
    assert blade.events[0].event_role == "water_slap"
    assert blade.droplet_events
    assert min(d[0] for d in blade.droplet_events) > 1.25


def _coffee_spoon(tmp_path):
    row, roots = driver(tmp_path, "A ceramic spoon in coffee", impact=False)
    return row, roots, extract_scene_observation(row, roots, 2.)


def test_spoon_entry_lands_in_delivery_window(tmp_path):
    _, _, coffee = _coffee_spoon(tmp_path)
    entry, = coffee.events
    assert .25 <= entry.time_s < .30
    assert 0 < entry.energy_j < .00015


def test_bubble_rate_follows_resolved_viscosity(tmp_path):
    row, roots, coffee = _coffee_spoon(tmp_path)
    assert coffee.viscosity_cst == pytest.approx(.45)
    thick = extract_scene_observation(dict(row, viscosity_cst=20.), roots, 2.)
    assert thick.viscosity_cst == 20.
    assert thick.bubble_rate_48k.max() < coffee.bubble_rate_48k.max()


def _capture_fluid_controls(renderer, monkeypatch):
    calls = []

    def capture(**controls):
        calls.append(controls)
        return np.zeros(controls["n_samples"])

    monkeypatch.setattr(renderer, "_call_fluid_c", capture)
    return calls


def _pour_obs():
    return CausalSceneObservation(
        "fluid_basin_stir", 1., SR, 4, fluid_submode="pour",
        power_w_48k=np.full(SR, .1), bubble_rate_48k=np.full(SR, 80.))


def test_fluid_controls_order_by_liquid_viscosity(renderer, monkeypatch):
    calls = _capture_fluid_controls(renderer, monkeypatch)
    obs = _pour_obs()
    spectra = []
    for name in ("milk_liquid", "clear_water", "brewed_coffee"):
        liquid = resolve_si_material(name)
        y, _ = renderer.render_stream_window(
            replace(obs, primary_material=name,
                    viscosity_cst=liquid.viscosity_cst))
        spectra.append(spectrum(y))
    milk, water, coffee = calls
    for key in ("min_r", "max_r"):
        assert milk[key] > water[key] > coffee[key]
    droplets = [len(c["droplet_events"]) for c in calls]
    assert droplets[0] < droplets[1] < droplets[2]
    assert milk["rise_f"] < water["rise_f"] < coffee["rise_f"]
    for band in (0, 1):
        assert spectra[0][band] < spectra[1][band] < spectra[2][band]


def test_fluid_controls_stay_continuous_across_viscosity(
        renderer, monkeypatch):
    calls = _capture_fluid_controls(renderer, monkeypatch)
    obs = _pour_obs()
    for nu in (7.999, 8.001):
        renderer.render_stream_window(replace(obs, viscosity_cst=nu))
    for key in ("min_r", "max_r", "exp_r", "rise_f"):
        assert calls[-1][key] == pytest.approx(calls[-2][key], rel=.001)


def _film_obs():
    t = np.arange(2*SR)/SR
    power = (np.where((t > .15) & (t < .52), .025, 0.)
             + np.where((t > .9) & (t < 1.65), .10, 0.))
    obs = CausalSceneObservation(
        "fluid_basin_stir", 2., len(t), 9, primary_material="heavy_oil",
        viscosity_cst=200., power_w_48k=power, mass_kg=.08,
        specimen_dims_m=(.035, .035, .015), vessel_height_m=.083)
    return obs, t, power


def test_film_drain_spends_only_delivered_work():
    obs, _, power = _film_obs()
    pressure, _ = film_drain(obs, SR)
    for cut in (SR//3, SR+179):
        prefix = replace(obs, n_samples=cut, duration_s=cut/SR,
                         power_w_48k=power[:cut])
        np.testing.assert_array_equal(film_drain(prefix, SR)[0],
                                      pressure[:cut])
    spend = np.cumsum(4*np.pi*pressure**2/AIR_IMPEDANCE - power)/SR
    assert max(spend) <= 1e-12


def test_film_drain_radiates_broadband_capillary_waves():
    obs, t, _ = _film_obs()
    pressure, count = film_drain(obs, SR)
    assert count >= 2
    assert np.std(pressure[(t > .2) & (t < .52)]) > .001
    assert np.std(pressure[(t > 1.) & (t < 1.65)]) > .003
    stream = pressure[SR:SR+SR//2].reshape(10, -1)
    assert min(np.sqrt(np.mean(stream**2, axis=1))) > .003
    f, psd = welch(stream.ravel(), SR, nperseg=1024)
    assert psd[(f > 350) & (f < 1200)].sum() > .30*psd.sum()
    _, psd = welch(pressure[int(.2*SR):int(.5*SR)], SR, nperseg=2048)
    assert psd.max()/psd.sum() < .35


def test_air_column_resonance_tracks_open_end_correction():
    height, radius = .12, .035
    fill = np.repeat([.12, .64], SR)
    noise = np.random.default_rng(8).standard_normal(len(fill))
    mode = air_column_noise(noise, fill, height, radius, 12., SR)
    for i, fraction in enumerate((.12, .64)):
        freq, psd = welch(mode[i*SR+SR//8:(i+1)*SR], SR, nperseg=4096)
        expected = 343/(4*(height*(1-fraction)+.61*radius))
        assert freq[psd.argmax()] == pytest.approx(expected, rel=.06)
    np.testing.assert_array_equal(air_column_noise(noise[:SR], fill[:SR], height, radius, 12., SR), mode[:SR])


def test_seated_object_mutes_residual_power(tmp_path, native_renderer):
    row, roots = driver(tmp_path, "An egg in a basin of water")
    t = np.arange(96)/24
    ee = np.zeros_like(t)
    ee[12] = .002
    np.savez(row["driver"], times=t, event_energy_j=ee, power_w=np.full_like(t, .045))
    obs = extract_scene_observation(row, roots, 4.)
    y = native_renderer.render_stream_window(obs)[0]
    assert not y[:SR//2].any()
    assert np.std(y[2*SR:]) < .003*np.std(y[SR//2:SR])
    assert [e.event_role for e in obs.events] == ["water_slap", "submerged_floor"]


def test_native_fluid_bands_follow_delivered_work(
        tmp_path, native_renderer):
    row, roots = driver(tmp_path, "A silicone turner in water")
    obs = extract_scene_observation(row, roots, 2.)
    slap = native_renderer.render_stream_window(obs)[0][SR//4:SR//4+2400]
    f, psd = welch(slap, SR, nperseg=512)
    assert psd[(f>800)&(f<4500)].sum() > .35*psd.sum()
    t = np.arange(3*SR)/SR
    power = np.where(t>1.75, .20, 0.)
    shake = np.where(t<1., .045, 0.)
    milk = CausalSceneObservation("fluid_basin_stir", 3., len(t), 8, primary_material="milk_liquid",
                                  viscosity_cst=2.6, fluid_submode="shake_pour", power_w_48k=power,
                                  aux_power_w_48k=shake, bubble_rate_48k=600*power)
    y = native_renderer.render_stream_window(milk)[0]
    for section, lo, hi in [(y[:SR], 450, 1350), (y[2*SR:], 550, 1650)]:
        f, psd = welch(section, SR, nperseg=1024)
        assert psd[(f>lo)&(f<hi)].sum() > .4*psd.sum()
    assert np.std(y[:SR]) < .35*np.std(y[2*SR:])


def test_native_liquid_submodes_spend_delivered_work(native_renderer):
    render = native_renderer
    gate = np.ones(SR)
    obs = CausalSceneObservation("fluid_basin_stir", 1., SR, 51, primary_material="clear_water",
                                viscosity_cst=1., fluid_submode="pour", power_w_48k=.11*gate,
                                bubble_rate_48k=100*gate, flow_mod_48k=gate)
    pour = render.render_stream_window(obs)[0]
    for sub, watts in [("slosh", .020), ("stir", .045), ("wall_stir", .15)]:
        gentle = replace(obs, fluid_submode=sub, power_w_48k=watts*gate, bubble_rate_48k=6*gate)
        y = render.render_stream_window(gentle)[0]
        assert np.sqrt(np.mean(y**2)/np.mean(pour**2)) < .42
        centroid = spectrum(y)[0]
        if sub == "slosh":
            assert centroid < 750.
        elif sub == "wall_stir":
            assert 700 < centroid < 1300
        else:
            assert 900 < centroid < 2500
        cut = 17593
        shorter = replace(gentle, n_samples=cut, duration_s=cut/SR, power_w_48k=gentle.power_w_48k[:cut],
                          bubble_rate_48k=gentle.bubble_rate_48k[:cut], flow_mod_48k=gate[:cut])
        np.testing.assert_array_equal(render.render_stream_window(shorter)[0], y[:cut])
        assert max(np.cumsum(4*np.pi*(y.astype(float)/GLOBAL_MIC_GAIN)**2/AIR_IMPEDANCE-watts)/SR) <= 1e-12



def test_receiver_trace_cannot_spend_future_driver_work(tmp_path):
    times = np.arange(48)/24
    power = np.where((times >= .5) & (times < 1.1), .05, 0.)
    path = tmp_path/"receiver.npz"
    np.savez(path, times=times, power_w=power, event_energy_j=np.zeros_like(times))
    fractions = np.clip((times-.2)*.7, 0., 1.)
    row = dict(driver=str(path), scene_channels=[("fluid", ("liquid", "receiver cavity"))],
               audit_frames=[{"time_s": t, "strict": {"source": 1-f, "receiver": f}}
                             for t, f in zip(times, fractions)])
    roots = dict(canonical=tmp_path, contacts=tmp_path)
    obs = extract_scene_observation(row, roots, 2.)
    assert not np.any(obs.power_w_48k[:SR//2]) and np.max(obs.power_w_48k[SR//2:]) > 0.
    # Change the future supply and receiver fractions independently.
    power[times >= 1.] *= 7
    np.savez(path, times=times, power_w=power, event_energy_j=np.zeros_like(times))
    for frame in row["audit_frames"][24:]:
        frame["strict"] = {"source": .05, "receiver": .95}
    changed = extract_scene_observation(row, roots, 2.)
    np.testing.assert_array_equal(changed.power_w_48k[:SR], obs.power_w_48k[:SR])


def test_blade_drips_follow_return_stroke(tmp_path):
    row, roots = driver(tmp_path, "A silicone turner in water")
    with np.load(row["driver"]) as z:
        t, ee = z["times"], z["event_energy_j"]
    power = np.zeros_like(t)
    power[6:12] = .09
    power[12:24] = .008
    power[24:30] = .06
    power[30:] = .008
    np.savez(row["driver"], times=t, power_w=power, event_energy_j=ee)
    obs = extract_scene_observation(row, roots, 2.)
    assert len(obs.droplet_events) == 2
    assert min(d[0] for d in obs.droplet_events) > t[30]
    assert not extract_scene_observation(row, roots, .95).droplet_events


def test_flat_spoon_proxy_stirs(tmp_path):
    row, roots = driver(tmp_path, "A ceramic spoon in a cup of coffee")
    config = tmp_path/"fixture.json"
    config.write_text(json.dumps({"scene": {"specimen": {"spawn": {"size": [.06, .06, .012]}}}}))
    row["evidence_files"] = {"config_json": str(config)}
    assert extract_scene_observation(row, roots, 2.).fluid_submode == "stir"
