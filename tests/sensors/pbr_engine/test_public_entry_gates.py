"""Regression gates at the public extractor and renderer entry points."""
import ast
from dataclasses import replace
import json
import re
from pathlib import Path
import tempfile

import numpy as np
import pytest
from scipy.signal import butter

from golden import assert_matches, render_canaries
from sensetwin.sensors.audio.pbr_engine import sim_bridge as bridge
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from test_physical_plan_gates import ENGINE_DIR, ROOT, listen_metrics, renderer


def fixture(kind, **fields):
    return CausalSceneObservation(kind, 2., 2*SR, 648, **fields)


def active():
    t = np.arange(2*SR)/SR
    return (t > .15) & (t < 1.8)


def test_approved_rigid_waveforms_match_golden(renderer):
    # Deterministic canaries cover geometry-dependent dipoles, clamped lids,
    # a supported vessel floor and the geometry-free tape transfer.
    assert_matches(render_canaries(renderer))


def _silent_after_work(y, gate):
    assert not np.any(y[~gate])


def _decays_after_work(y, gate):
    # Stored pressure or shell strain can decay briefly after work stops.
    assert np.max(np.abs(y[-1200:])) < 1.e-6


@pytest.mark.parametrize(
    "submode, watts, tears, centroid, rms, tail", [
        ("paper_tear", .008, False, (1800, 3000), (-34, -28),
         _silent_after_work),
        ("paper_tear", .010, True, (2000, 3300), (-33, -26),
         _silent_after_work),
        ("polymer_crinkle", .008, False, (4500, 7000), (-48, -39),
         _decays_after_work),
        ("adhesive_peel", .008, False, (2400, 3600), (-34, -28),
         _silent_after_work),
        ("open_cell_foam", .006, False, (1400, 2200), (-46, -38),
         _decays_after_work),
        ("yarn_creak", .0025, False, (550, 1500), (-55, -47),
         _silent_after_work),
    ],
    ids=["paper-tear", "paper-tear-snaps", "polymer-crinkle",
         "adhesive-peel", "open-cell-foam", "yarn-creak"])
def test_continuum_render_matches_submode_signature(
        renderer, monkeypatch, submode, watts, tears, centroid, rms, tail):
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
    tail(y, gate)
    if "micro_snaps" in meta:
        assert 100 < meta["micro_snaps"] < 810


def test_future_tear_changes_post_onset_audio(renderer):
    obs = fixture("soft_deform_fracture", soft_submode="paper_tear", power_w_48k=.008*active())
    base = renderer.render_mono_48k(obs)[0]
    ev = DiscreteStrikeEvent(.9, .00038, .28, .0001)
    y = renderer.render_mono_48k(replace(obs, events=[ev]))[0]
    louder = renderer.render_mono_48k(replace(obs, events=[replace(ev, energy_j=.0038)]))[0]
    k = round(ev.time_s*SR)
    np.testing.assert_array_equal(y[:k], base[:k])
    assert np.max(abs(louder[k:k+240])) > np.max(abs(y[k:k+240]))


GRAIN_WALLS = [
    ("fine_grain", "rigid_chute", (3400, 4600)),
    ("seed_grain", "ceramic", (2000, 3200)),
    ("bean_grain", "hardwood", (1200, 2200)),
    ("mineral_stone", "mineral_stone", (1600, 2800)),
    ("ceramic", "ceramic", (2400, 3800)),
]
GRAIN_IDS = ["fine-grain-on-chute", "seed-on-ceramic", "bean-on-hardwood",
             "stone-on-stone", "ceramic-on-ceramic"]


def _grain_flow(renderer, grain, wall):
    obs = fixture(
        "granular_flow", primary_material=grain, secondary_material=wall,
        power_w_48k=.03*active(),
        events=[DiscreteStrikeEvent(
            t, .00015, .38, .0001, event_role="grain")
            for t in np.arange(.17, 1.8, .08)])
    audio, meta = renderer.render_mono_48k(obs)
    return obs, audio, meta


@pytest.mark.parametrize("grain, wall, band", GRAIN_WALLS, ids=GRAIN_IDS)
def test_grain_spectrum_occupies_wall_band(renderer, grain, wall, band):
    _, audio, meta = _grain_flow(renderer, grain, wall)
    assert band[0] < listen_metrics(audio)[1] < band[1]
    assert meta["grain_track_energy"] > 0 and meta["bed_track_energy"] > 0
    assert np.all(np.diff(meta["grain_modes_hz"]) > 0)


@pytest.mark.parametrize(
    "grain, wall", [(grain, wall) for grain, wall, _ in GRAIN_WALLS],
    ids=GRAIN_IDS)
def test_grain_contact_follows_receiver_softness(renderer, grain, wall):
    obs, _, meta = _grain_flow(renderer, grain, wall)
    _, swapped = renderer.render_mono_48k(
        replace(obs, secondary_material="elastic_rubber"))
    assert swapped["grain_contact_s"] > meta["grain_contact_s"]


@pytest.mark.parametrize(
    "watts, speed", [(.0051, .067), (.0017, .44)],
    ids=["low-speed", "high-speed"])
def test_low_traction_roll_matches_quiet_band(renderer, watts, speed):
    gate = active()
    obs = fixture("solid_sphere_roll_collide", primary_material="wood_medium", secondary_material="hardwood",
                  mass_kg=.142, load_n_48k=1.39*gate, power_w_48k=watts*gate, travel_speed_48k=speed*gate)
    signal, _ = renderer.render_mono_48k(obs)
    _, center, _, (rms, peak) = listen_metrics(signal)
    assert -46 < rms < -36 and -33 < peak < -24 and 250 < center < 650
    assert not np.any(signal[~gate])


@pytest.mark.parametrize(
    "sub, a, b",
    [("spatula", "aluminum", "steel"),
     ("soft_wipe", "soft_foam", "porcelain")],
    ids=["spatula", "soft-wipe"])
def test_low_load_guided_contact_stays_quiet(renderer, sub, a, b):
    obs = fixture("planar_guided_slide", primary_material=a, secondary_material=b, slide_submode=sub,
                  load_n_48k=3.*active(), slip_speed_48k=.03*active())
    assert -42 < listen_metrics(renderer.render_mono_48k(obs)[0])[3][0] < -34


def test_inference_sweeps_return_calibrated_values():
    pbf = [bridge.infer_pbf_viscosity_cst(4096, v)
           for v in (0., .015, .04, .16)]
    np.testing.assert_allclose(
        pbf, [1, 4.276492, 76.902327, 3162.27766], rtol=1e-6)
    assert bridge.infer_mpm_viscosity_cst(.018, .5) == pytest.approx(
        1.560986)
    np.testing.assert_allclose(
        [bridge.infer_vbd_excitation_scale(16e6, i)
         for i in (12, 24, 48, 96)],
        [.476032, .641210, .825740, 1], rtol=1e-6)
    assert bridge.infer_coarse_dem_rate_scale(.006, .003) == 8


def test_legacy_flag_bypasses_mpm_inference():
    assert bridge.infer_mpm_viscosity_cst(
        .018, .5, legacy_post_init_noop=True) == 1


@pytest.mark.parametrize(
    "invalid", [float("nan"), -1., True], ids=["nan", "negative", "bool"])
def test_inferred_viscosity_rejects_invalid_input(invalid):
    with pytest.raises(ValueError):
        bridge.infer_pbf_viscosity_cst(4096, invalid)


def test_calibrated_table_rejects_tampering(monkeypatch):
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        path = Path(folder)/"tables.json"
        doc = json.loads(bridge.TABLE_PATH.read_bytes())
        doc["warp_pbf"]["lambda_hat_grid"][0][1] *= 2
        path.write_text(json.dumps(doc))
        from sensetwin.sensors.audio.pbr_engine.core import calibration
        monkeypatch.setattr(calibration, "TABLE_PATH", path)
        calibration._tables.cache_clear()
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


def test_fluid_solver_metadata_reaches_observation():
    ch = [["fluid", ["water", "receiver cavity"]]]
    inferred = extract(ch, particle_count=4096, xsph_viscosity=.04)
    assert inferred.viscosity_cst == pytest.approx(76.902327)
    explicit = extract(ch, particle_count=4096, xsph_viscosity=.04, kinematic_viscosity_m2_s=1e-6)
    assert explicit.viscosity_cst == 1 and explicit.vessel_cup_mix > .3
    assert max(explicit.bubble_rate_48k) > 120 and max(inferred.bubble_rate_48k) < max(explicit.bubble_rate_48k)
    assert extract(ch, voxel_size_m=.018, mpm_viscosity_pa_s=.5).viscosity_cst == pytest.approx(1.560986)


def test_dem_coarsening_preserves_grain_tuning(renderer):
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


def test_fluid_submode_drives_native_controls(renderer, monkeypatch):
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
def test_woven_sheet_stays_in_band(renderer, submode):
    renderer.lib._dry_fir_cache = {}
    renderer._shelf_2k_sos = butter(2, 2000., btype="high", fs=SR, output="sos")
    obs = fixture("soft_deform_fracture", soft_submode=submode, power_w_48k=.01*active())
    y, _ = renderer.render_mono_48k(obs)
    assert 1000 < listen_metrics(y)[1] < 2300


def _quiet_liquid(**_):
    return np.zeros(2*SR)


def _graded_liquid(renderer):
    def liquid(**args):
        assert args["shear_g"] == pytest.approx(
            .45*renderer.MIC_GAIN_FLUID_SHEAR)
        assert args["bub_g"] == pytest.approx(
            1.40*renderer.MIC_GAIN_FLUID_BUBBLE)
        return np.zeros(2*SR)
    return liquid


def _water_plunge(renderer, monkeypatch, liquid):
    monkeypatch.setattr(renderer, "_call_fluid_c", liquid)
    obs = fixture(
        "granular_flow", granular_submode="water_plunge",
        primary_material="ceramic", secondary_material="water_coffee",
        events=[DiscreteStrikeEvent(
            .3, .0003, .38, .0002, event_role="dry_chute_grain")])
    return renderer.render_mono_48k(obs)


def test_water_entry_preserves_dry_grains(renderer, monkeypatch):
    y, meta = _water_plunge(renderer, monkeypatch, _quiet_liquid)
    assert (meta["dry_cup_grains"] == 1
            and not np.any(y[:round(.3*SR)])
            and np.max(abs(y)) > .001)


def test_water_entry_scales_native_liquid_gains(renderer, monkeypatch):
    _water_plunge(renderer, monkeypatch, _graded_liquid(renderer))


def test_fluid_abi_parameter_order():
    source = (ENGINE_DIR/"native"/"sdt_fluid.cpp").read_text(encoding="utf8")
    prototype = re.search(r'PBR_ABI int sdt_pbr_render_fluid_stir\(([^)]*)\)', source).group(1)
    params = [" ".join(param.split()) for param in prototype.split(",")]
    assert params == [
        "const double *power_w", "const double *aux_power_w", "const double *flow_mod",
        "const double *bubble_rate_hz", "const double *fill_fraction", "double min_radius_m",
        "double max_radius_m", "double exp_radius", "double rise_factor", "double viscosity_cst",
        "double shear_gain", "double bubble_gain", "double cup_height_m", "double cup_radius_m",
        "double cup_q", "double cup_mix", "const double *drop_times_s", "const double *drop_radii_m",
        "const double *drop_amps", "int n_drops", "uint64_t seed", "double sample_rate",
        "double *out_audio", "int n_samples"]


def test_engine_dispatch_ignores_case_identifiers():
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


@pytest.mark.parametrize("kind, fields, role", [
    ("granular_flow",
     {"primary_material": "bean_grain", "secondary_material": "hardwood"},
     "grain"),
    ("soft_deform_fracture", {"soft_submode": "paper_tear"},
     "paper_tear"),
], ids=["grain-strike", "paper-tear"])
def test_discrete_event_yields_confined_strike(renderer, kind, fields, role):
    ev = DiscreteStrikeEvent(.3, .00035, .35, .00012, event_role=role)
    obs = fixture(kind, events=[ev], **fields)
    y, _ = renderer.render_mono_48k(obs)
    assert len(y) == obs.n_samples and not np.any(y[:round(.3*SR)])
    assert np.max(abs(y)) > .001 and not np.any(y[SR:])
