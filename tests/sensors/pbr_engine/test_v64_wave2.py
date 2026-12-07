"""Wave 2 regression gates at the public extractor and renderer entry points."""
import ast
from dataclasses import replace
import hashlib
import json
import re
from pathlib import Path
import tempfile

import numpy as np
import pytest
from scipy.signal import butter

from sensetwin.sensors.audio.pbr_engine import sim_bridge as bridge
from sensetwin.sensors.audio.pbr_engine.layer1_extractor import CausalSceneObservation, DiscreteStrikeEvent, SR, extract_scene_observation
from test_v6_principled_layer2 import ENGINE_DIR, ROOT, canary_observations, listen_metrics, renderer


def fixture(kind, **fields):
    return CausalSceneObservation(kind, 2., 2*SR, 648, **fields)


def active():
    t = np.arange(2*SR)/SR
    return (t > .15) & (t < 1.8)


def test_approved_rigid_waveform_hashes(renderer):
    # Deterministic renderer canaries, including geometry-dependent dipoles,
    # clamped lids and a supported vessel floor.
    expected = {
        "cup": "7f7e3b7a267dc067a04d48ffcb85a0836aed4755414fcbe7cca0553368b3fe96",
        "box_center": "280f4a3e49a0702ba9d4d2e74634f5288493d3100ee64c3c88b115d6d5076fd2",
        "box_edge": "da3aab4dd44a45429e7584675410633ecc7261b3b04f84d8680bd17ec0bce2c8",
        "wood_light": "985f7bae2ad8773dd8ee4893abad11d83df553cdd68702f4cd7ef20925336f71",
        "wood_strong": "5c31c0426c2267c56ac3e0d9e5fefa2caea49f80e0a8f0071afcd59e2f1c1242",
        "nest": "e0c382c86741e77066ff4cf8da2742f01e6fef639a656f045c540a2b7ed35bf7",
        "slide_hit": "6d310b497e292ccac155bbe4224f0c77403990be8ad3e0ae1337b80ac831f875",
        "slide_miss": "388f36504d5754919dae0f6272bc8b103ed0b1725a778d8d562d02c1a0d2b2d2",
        "mat": "bdfd498d70f1076608c984afbb0f80c893a0c3df5ab36aaf2a7a5990a7c3ab7a",
    }
    actual = {name: hashlib.sha256(renderer.render_mono_48k(obs)[0].tobytes()).hexdigest()
              for name, obs in canary_observations().items()}
    assert actual == expected


@pytest.mark.parametrize("submode,watts,tears,centroid,rms", [
    ("paper_tear", .008, False, (1800, 3000), (-34, -28)),
    ("paper_tear", .010, True, (2000, 3300), (-33, -26)),
    ("polymer_crinkle", .008, False, (4500, 7000), (-48, -39)),
    ("adhesive_peel", .008, False, (2400, 3600), (-34, -28)),
    ("open_cell_foam", .006, False, (1400, 2200), (-46, -38)),
    ("yarn_creak", .0025, False, (550, 1500), (-55, -47)),
])
def test_continuum_work_and_spectrum(renderer, monkeypatch, submode, watts, tears, centroid, rms):
    gate = active()
    def silent_bearing(**kw):
        assert np.all(kw["slip_48k"][~gate] == 0)
        assert max(kw["load_48k"]) == pytest.approx(2.8)
        return np.zeros(len(gate))
    monkeypatch.setattr(renderer, "_call_lugre_c", silent_bearing)
    events = [DiscreteStrikeEvent(x, .00038, .28, .0001) for x in np.arange(.17, 1.8, .22)] if tears else []
    obs = fixture("soft_deform_fracture", soft_submode=submode, power_w_48k=gate*watts, events=events)
    y, meta = renderer.render_mono_48k(obs)
    _, center, _, (act, peak) = listen_metrics(y)
    assert centroid[0] < center < centroid[1] and rms[0] < act < rms[1]
    assert peak < -2 and not np.any(y[:np.flatnonzero(gate)[0]])
    if submode in {"open_cell_foam", "polymer_crinkle"}:
        # Stored pressure or shell strain can decay briefly after work stops.
        assert np.max(np.abs(y[-1200:])) < 1.e-6
    else:
        assert not np.any(y[~gate])
    if "micro_snaps" in meta:
        assert 100 < meta["micro_snaps"] < 810


def test_future_tear_preserves_crumpling_prefix_and_macro_work(renderer):
    obs = fixture("soft_deform_fracture", soft_submode="paper_tear", power_w_48k=.008*active())
    base = renderer.render_mono_48k(obs)[0]
    ev = DiscreteStrikeEvent(.9, .00038, .28, .0001)
    y = renderer.render_mono_48k(replace(obs, events=[ev]))[0]
    louder = renderer.render_mono_48k(replace(obs, events=[replace(ev, energy_j=.0038)]))[0]
    k = round(ev.time_s*SR)
    np.testing.assert_array_equal(y[:k], base[:k])
    assert np.max(abs(louder[k:k+240])) > np.max(abs(y[k:k+240]))


@pytest.mark.parametrize("grain,wall,band", [
    ("fine_grain", "rigid_chute", (3400, 4600)), ("seed_grain", "ceramic", (2000, 3200)),
    ("bean_grain", "hardwood", (1200, 2200)), ("mineral_stone", "mineral_stone", (1600, 2800)),
    ("ceramic", "ceramic", (2400, 3800))])
def test_grain_spectrum_and_receiver_coupling(renderer, grain, wall, band):
    gate = active()
    obs = fixture("granular_flow", primary_material=grain, secondary_material=wall,
                  power_w_48k=.03*gate, events=[DiscreteStrikeEvent(t, .00015, .38, .0001,
                  event_role="grain") for t in np.arange(.17, 1.8, .08)])
    audio, meta = renderer.render_mono_48k(obs)
    assert band[0] < listen_metrics(audio)[1] < band[1]
    assert meta["grain_track_energy"] > 0 and meta["bed_track_energy"] > 0
    assert np.all(np.diff(meta["grain_modes_hz"]) > 0)
    _, swapped = renderer.render_mono_48k(replace(obs, secondary_material="elastic_rubber"))
    assert swapped["grain_contact_s"] > meta["grain_contact_s"]


@pytest.mark.parametrize("watts,speed", [(.0051, .067), (.0017, .44)])
def test_low_traction_roll(renderer, watts, speed):
    gate = active()
    obs = fixture("solid_sphere_roll_collide", primary_material="wood_medium", secondary_material="hardwood",
                  mass_kg=.142, load_n_48k=1.39*gate, power_w_48k=watts*gate, travel_speed_48k=speed*gate)
    signal, _ = renderer.render_mono_48k(obs)
    _, center, _, (rms, peak) = listen_metrics(signal)
    assert -46 < rms < -36 and -33 < peak < -24 and 250 < center < 650
    assert not np.any(signal[~gate])


@pytest.mark.parametrize("sub,a,b", [("spatula", "aluminum", "steel"), ("soft_wipe", "soft_foam", "porcelain")])
def test_low_load_guided_contact(renderer, sub, a, b):
    obs = fixture("planar_guided_slide", primary_material=a, secondary_material=b, slide_submode=sub,
                  load_n_48k=3.*active(), slip_speed_48k=.03*active())
    assert -42 < listen_metrics(renderer.render_mono_48k(obs)[0])[3][0] < -34


def test_calibrated_sweeps_precedence_and_tamper(monkeypatch):
    pbf = [bridge.infer_pbf_viscosity_cst(4096, v) for v in (0., .015, .04, .16)]
    np.testing.assert_allclose(pbf, [1, 4.276492, 76.902327, 3162.27766], rtol=1e-6)
    assert bridge.infer_mpm_viscosity_cst(.018, .5) == pytest.approx(1.560986)
    assert bridge.infer_mpm_viscosity_cst(.018, .5, legacy_post_init_noop=True) == 1
    np.testing.assert_allclose([bridge.infer_vbd_excitation_scale(16e6, i) for i in (12, 24, 48, 96)],
                               [.476032, .641210, .825740, 1], rtol=1e-6)
    assert bridge.infer_coarse_dem_rate_scale(.006, .003) == 8
    for invalid in (float("nan"), -1., True):
        with pytest.raises(ValueError):
            bridge.infer_pbf_viscosity_cst(4096, invalid)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        path = Path(folder)/"tables.json"
        doc = json.loads(bridge.TABLE_PATH.read_bytes())
        doc["warp_pbf"]["lambda_hat_grid"][0][1] *= 2
        path.write_text(json.dumps(doc))
        monkeypatch.setattr(bridge, "TABLE_PATH", path)
        bridge._tables.cache_clear()
        with pytest.raises(ValueError, match="SHA-256"):
            bridge.infer_vbd_excitation_scale(16e6, 24)


def extract(channels, **metadata):
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        driver = Path(folder)/"driver.npz"
        times = np.arange(24)/30.
        np.savez(driver, times=times, power_w=np.full(24, .11),
                 event_energy_j=np.where(np.arange(24)%4 == 1, .0004, 0.),
                 extra_meta_json=json.dumps(metadata))
        return extract_scene_observation({"driver": str(driver), "scene_channels": channels},
                                         {"canonical": folder, "contacts": folder}, .8)


def test_fluid_solver_metadata_at_extractor():
    ch = [["fluid", ["water", "receiver cavity"]]]
    inferred = extract(ch, particle_count=4096, xsph_viscosity=.04)
    assert inferred.viscosity_cst == pytest.approx(76.902327)
    explicit = extract(ch, particle_count=4096, xsph_viscosity=.04, kinematic_viscosity_m2_s=1e-6)
    assert explicit.viscosity_cst == 1 and explicit.vessel_cup_mix > .3
    assert max(explicit.bubble_rate_48k) > 120 and max(inferred.bubble_rate_48k) < max(explicit.bubble_rate_48k)
    assert extract(ch, voxel_size_m=.018, mpm_viscosity_pa_s=.5).viscosity_cst == pytest.approx(1.560986)


def test_dem_coarsening_changes_rate_without_retuning_grains(renderer):
    obs = extract([["granular", ["beans", "hardwood"]]], sim_grain_radius_m=.012)
    assert obs.grain_rate_scale == 8
    # Fixed measured packet flux and measured continuous work.
    obs = replace(obs, grain_rate_hz_48k=500*np.ones(obs.n_samples), power_w_48k=np.full(obs.n_samples,.008))
    single, first = renderer.render_mono_48k(replace(obs, grain_rate_scale=1))
    coarse, second = renderer.render_mono_48k(obs)
    assert second["grain_modes_hz"] == first["grain_modes_hz"]
    assert second["grain_contact_s"] == first["grain_contact_s"]
    assert not np.array_equal(single, coarse)
    assert .75 < first["bed_track_energy"]/second["bed_track_energy"] < 1.25


def test_pour_and_slosh_native_controls(renderer, monkeypatch):
    calls = []
    def record(**kwargs):
        calls.append(kwargs)
        return np.zeros(2*SR)
    monkeypatch.setattr(renderer, "_call_fluid_c", record)
    obs = fixture("fluid_basin_stir", fluid_submode="fill", bubble_rate_48k=250.*active(),
                  power_w_48k=.1*active(), flow_mod_48k=1.*active(), fill_fraction_48k=np.linspace(0,.85,2*SR))
    for sub, visc in [("fill",1.), ("pour",20.), ("slosh",1.)]:
        renderer.render_mono_48k(replace(obs, fluid_submode=sub, viscosity_cst=visc))
    water, thick, slosh = calls
    assert water["min_r"] < thick["min_r"] and water["rise_f"] > thick["rise_f"]
    assert water["cup_q"] == 5.4
    assert water["droplet_events"] and thick["droplet_events"]
    assert len(water["droplet_events"]) > len(thick["droplet_events"])
    assert not np.any(slosh["power_w"]) and not np.any(slosh["bubble_rate_hz"])
    assert len(slosh["droplet_events"]) < len(water["droplet_events"])/10


@pytest.mark.parametrize("submode", ["fabric_rub", "fabric_fold", "fabric_drape"])
def test_woven_sheet_band(renderer, submode):
    renderer.lib._dry_fir_cache = {}
    renderer._shelf_2k_sos = butter(2, 2000., btype="high", fs=SR, output="sos")
    obs = fixture("soft_deform_fracture", soft_submode=submode, power_w_48k=.01*active())
    y, _ = renderer.render_mono_48k(obs)
    assert 1000 < listen_metrics(y)[1] < 2300


def test_water_entry_preserves_dry_grains_and_native_liquid_balance(renderer, monkeypatch):
    def quiet_liquid(**args):
        assert args["shear_g"] == pytest.approx(.45*renderer.MIC_GAIN_FLUID_SHEAR)
        assert args["bub_g"] == pytest.approx(1.40*renderer.MIC_GAIN_FLUID_BUBBLE)
        return np.zeros(2*SR)
    monkeypatch.setattr(renderer, "_call_fluid_c", quiet_liquid)
    obs = fixture("granular_flow", granular_submode="water_plunge", primary_material="ceramic",
                  secondary_material="water_coffee", events=[DiscreteStrikeEvent(.3, .0003, .38,
                  .0002, event_role="dry_chute_grain")])
    y, meta = renderer.render_mono_48k(obs)
    assert meta["dry_cup_grains"] == 1 and not np.any(y[:round(.3*SR)]) and np.max(abs(y)) > .001


def test_fluid_abi_and_engine_dispatch_inputs():
    source = (ENGINE_DIR/"native"/"sdt_fluid_stream.cpp").read_text(encoding="utf8")
    prototype = re.search(r'extern "C" int sdt_pbr_render_fluid_stir\(([^)]*)\)', source).group(1)
    params = [" ".join(param.split()) for param in prototype.split(",")]
    assert params == [
        "const double *power_w", "const double *aux_power_w", "const double *flow_mod",
        "const double *bubble_rate_hz", "const double *fill_fraction", "double min_radius_m",
        "double max_radius_m", "double exp_radius", "double rise_factor", "double viscosity_cst",
        "double shear_gain", "double bubble_gain", "double cup_height_m", "double cup_radius_m",
        "double cup_q", "double cup_mix", "const double *drop_times_s", "const double *drop_radii_m",
        "const double *drop_amps", "int n_drops", "uint64_t seed", "double sample_rate",
        "double *out_audio", "int n_samples"]
    for path in (ENGINE_DIR).glob("*.py"):
        engine = path.read_text(encoding="utf8")
        assert not re.search(r"\bP[1-7][_/][0-9]{2}\b", engine)
        for node in ast.walk(ast.parse(engine)):
            key = None
            if isinstance(node, ast.Subscript):
                key = node.slice
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "get" and node.args:
                key = node.args[0]
            if isinstance(key, ast.Constant):
                assert "prompt" not in str(key.value).lower()
            if isinstance(node, ast.Compare) and "variant" in ast.unparse(node).lower():
                assert not any(isinstance(v, ast.Constant) and v.value in ("A", "B", "C", "D")
                               for v in ast.walk(node))


@pytest.mark.parametrize("kind,fields", [
    ("granular_flow", {"primary_material": "bean_grain", "secondary_material": "hardwood"}),
    ("soft_deform_fracture", {"soft_submode": "paper_tear"})])
def test_discrete_work_without_continuous_meter(renderer, kind, fields):
    role = "grain" if kind == "granular_flow" else "paper_tear"
    ev = DiscreteStrikeEvent(.3, .00035, .35, .00012, event_role=role)
    obs = fixture(kind, events=[ev], **fields)
    y, _ = renderer.render_mono_48k(obs)
    assert len(y) == obs.n_samples and not np.any(y[:round(.3*SR)])
    assert np.max(abs(y)) > .001 and not np.any(y[SR:])
