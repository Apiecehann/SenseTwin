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

from sensetwin.sensors.audio.pbr_engine import sim_bridge as bridge
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.material.preset.library import (
    PBRAcousticLibrary,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.si_materials import SI_MATERIALS
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from reference_kernel import ReferenceSymbol
from test_physical_plan_gates import ENGINE_DIR, ROOT, listen_metrics
from public_gate_material_contacts import (
    active,
    test_continuum_render_matches_submode_signature,
    test_continuum_submode_centroids_are_ordered,
    test_future_tear_changes_post_onset_audio,
    test_low_load_guided_contact_stays_quiet,
    test_low_traction_roll_matches_quiet_band,
)


@pytest.fixture
def renderer():
    obj = PBRPhysicalRenderer.__new__(PBRPhysicalRenderer)
    obj.sdt_so = ReferenceSymbol()
    obj.native_batch = NativeBatch(obj.sdt_so)
    lib = PBRAcousticLibrary.__new__(PBRAcousticLibrary)
    lib._strip_cache = {
        material.scrape_strip: (np.sin(np.arange(1024)*.7), .00001394068, 1.)
        for material in SI_MATERIALS.values() if material.scrape_strip}
    lib._strip_grain_cache = {
        material.scrape_strip: (np.sin(np.arange(128)*.7), .0035)
        for material in SI_MATERIALS.values() if material.scrape_strip}
    obj.lib = lib
    return obj


def fixture(kind, **fields):
    return CausalSceneObservation(kind, 2., 2*SR, 648, **fields)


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
    audio, meta = renderer.render_stream_window(obs)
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
    _, swapped = renderer.render_stream_window(
        replace(obs, secondary_material="elastic_rubber"))
    assert swapped["grain_contact_s"] > meta["grain_contact_s"]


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
    single, first = renderer.render_stream_window(replace(obs, grain_rate_scale=1))
    coarse, second = renderer.render_stream_window(obs)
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
        renderer.render_stream_window(replace(obs, fluid_submode=sub, viscosity_cst=visc))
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
    y, _ = renderer.render_stream_window(obs)
    assert 1000 < listen_metrics(y)[1] < 2300


def _quiet_liquid(**_):
    return np.zeros(2*SR)


def _graded_liquid(renderer):
    def liquid(**args):
        assert args["shear_g"] == pytest.approx(
            .45*renderer.SHEAR_SOURCE_AMP)
        assert args["bub_g"] == pytest.approx(
            1.40*renderer.BUBBLE_SOURCE_AMP)
        return np.zeros(2*SR)
    return liquid


def _water_plunge(renderer, monkeypatch, liquid):
    monkeypatch.setattr(renderer, "_call_fluid_c", liquid)
    obs = fixture(
        "granular_flow", granular_submode="water_plunge",
        primary_material="ceramic", secondary_material="water_coffee",
        events=[DiscreteStrikeEvent(
            .3, .0003, .38, .0002, event_role="dry_chute_grain")])
    return renderer.render_stream_window(obs)


def test_water_entry_preserves_dry_grains(renderer, monkeypatch):
    y, meta = _water_plunge(renderer, monkeypatch, _quiet_liquid)
    assert (meta["dry_cup_grains"] == 1
            and not np.any(y[:round(.3*SR)])
            and np.max(abs(y)) > .001)


def test_water_entry_scales_native_liquid_gains(renderer, monkeypatch):
    _water_plunge(renderer, monkeypatch, _graded_liquid(renderer))


def test_fluid_job_parameter_order():
    from sensetwin.sensors.audio.pbr_engine.render.native_batch import PbrFluidJob

    assert [name for name, _kind in PbrFluidJob._fields_] == [
        "power_w", "aux_power_w", "flow_mod", "bubble_rate_hz",
        "fill_fraction", "min_radius_m", "max_radius_m", "exp_radius",
        "rise_factor", "viscosity_cst", "shear_gain", "bubble_gain",
        "cup_height_m", "cup_radius_m", "cup_q", "cup_mix",
        "drop_times_s", "drop_radii_m", "drop_amps", "n_drops", "seed",
        "out_audio", "n_samples"]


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
    y, _ = renderer.render_stream_window(obs)
    assert len(y) == obs.n_samples and not np.any(y[:round(.3*SR)])
    assert np.max(abs(y)) > .001 and not np.any(y[SR:])
