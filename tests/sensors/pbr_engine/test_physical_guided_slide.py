"""Guided-slide, joint, and cantilever rendering."""
from dataclasses import replace
import math
import tempfile
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.physics.body import compile_body_resonator
from sensetwin.sensors.audio.pbr_engine.physics.slide import compile_two_body_slide_plan
from sensetwin.sensors.audio.pbr_engine.core.observation import DiscreteStrikeEvent
from sensetwin.sensors.audio.pbr_engine.extraction.extract import extract_scene_observation
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material as material
from physical_fixtures import (
    MECHANISMS,
    ROOT,
    canary_observations,
    compile_obs,
    observation,
    renderer,
    _cantilever_render,
    _rolling_sidecar,
    _tape_measure_joint,
    _wood_drawer_joint,
    guided_observation,
)
from audio_metrics import (
    listen_metrics,
)


@pytest.mark.parametrize(("mode", "moving", "surface", "low", "high"), [
    ("planar", "hardwood", "wood_medium", 650, 1250),
    ("wood_spin", "hardwood", "wood_medium", 650, 1250),
    ("spatula", "aluminum", "steel", 1800, 3200),
    ("stylus", "aluminum", "hardwood", 1800, 3200),
    ("abrasive", "mineral_stone", "hardwood", 1800, 3500),
    ("soft_wipe", "soft_foam", "porcelain", 900, 1800),
    ("brush_sweep", "brush_bristle", "hardwood", 1800, 3500)],
    ids=["planar", "wood-spin", "spatula", "stylus", "abrasive", "soft-wipe", "brush-sweep"])
def test_guided_slide_material_matches_surface(renderer, mode, moving, surface, low, high):
    obs = guided_observation(mode, moving, surface)
    a, b, table = renderer._contact_geometry(obs)
    assert b == table and b.material == surface
    signal, meta = renderer.render_stream_window(obs)
    _, center, band, _ = listen_metrics(signal)
    assert low < center < high and band(6000, 12000) < .02
    assert meta["slide_surface_material"] == surface


def test_abrasive_guided_slide_uses_sandpaper(renderer):
    obs = guided_observation("abrasive", "mineral_stone", "hardwood")
    a, b, table = renderer._contact_geometry(obs)
    slide = compile_two_body_slide_plan(material("mineral_stone"), material("hardwood"), a, b, obs.contact_mu, guided=True)
    assert slide.strip == "sandpaper" and a.contact_radius_m == material("mineral_stone").surface_roughness_m


@pytest.mark.parametrize(("mode", "moving", "surface"), [
    ("spatula", "aluminum", "steel"),
    ("stylus", "aluminum", "hardwood")],
    ids=["spatula", "stylus"])
def test_metal_guided_slide_uses_small_contact(renderer, mode, moving, surface):
    obs = guided_observation(mode, moving, surface)
    a, b, table = renderer._contact_geometry(obs)
    slide = compile_two_body_slide_plan(material(moving), material(surface), a, b, obs.contact_mu, guided=True)
    assert .002 <= a.contact_radius_m <= .004 and 1800 < slide.cutoff_hz < 3200
    assert len(slide.receiver.frequency_hz) > len(compile_body_resonator(material(surface), b).frequency_hz)


@pytest.mark.parametrize(("mode", "moving", "surface"), [
    ("planar", "hardwood", "wood_medium"),
    ("wood_spin", "hardwood", "wood_medium")],
    ids=["planar", "wood-spin"])
def test_wood_guided_slide_stays_audible(renderer, mode, moving, surface):
    obs = guided_observation(mode, moving, surface)
    signal, _ = renderer.render_stream_window(obs)
    _, _, _, (active, peak) = listen_metrics(signal)
    assert -40 < active < -26 and peak <= 1.0


@pytest.mark.parametrize(("mode", "moving", "surface", "role"), [
    ("stylus", "aluminum", "hardwood", "rail_clank"),
    ("seam_cross", "hardwood", "aluminum", "seam_tick"),
    ("ridged_scrape", "aluminum", "steel", "ridge_tooth")],
    ids=["stylus", "seam-cross", "ridged-scrape"])
def test_guided_discrete_work_is_causal(renderer, mode, moving, surface, role):
    obs = guided_observation(mode, moving, surface)
    event = DiscreteStrikeEvent(.30, .00065, .14, .0002, event_role=role)
    dry, _ = renderer.render_stream_window(obs)
    wet, meta = renderer.render_stream_window(replace(obs, events=[event]))
    at = round(.30*SR)
    np.testing.assert_array_equal(dry[:at], wet[:at])
    assert meta["events_count"] == 1 and meta["tau_c_s"][0] > 0
    assert np.max(abs(wet[at:]-dry[at:])) > .001


@pytest.mark.parametrize(("joint", "low", "high"), [
    (_wood_drawer_joint, 650, 1400),
    (_tape_measure_joint, 2000, 3200)],
    ids=["wood-drawer", "tape-measure"])
def test_joint_coast_falls_in_band(renderer, joint, low, high):
    coast, _ = renderer.render_stream_window(joint())
    assert low < listen_metrics(coast)[1] < high


@pytest.mark.parametrize("joint", [_wood_drawer_joint, _tape_measure_joint],
                         ids=["wood-drawer", "tape-measure"])
def test_joint_stop_preserves_coast_prefix(renderer, joint):
    obs = joint()
    coast, _ = renderer.render_stream_window(obs)
    event = DiscreteStrikeEvent(.3, .001, .2, .00015, event_role="stop")
    full, meta = renderer.render_stream_window(replace(obs, events=[event]))
    np.testing.assert_array_equal(coast[:int(.3*SR)], full[:int(.3*SR)])
    assert meta["events_count"] == 1 and np.max(abs(full-coast)) > .006


@pytest.mark.parametrize(("joint", "key", "old_gain", "old_db"), [
    ("hinge", "lubricated_hinge_bearing", 260., -51.1),
    ("interference_plug", "copper_spring", 210., -45.)],
    ids=["hinge", "interference-plug"])
def test_joint_mount_reads_velocity_in_si(
        renderer, monkeypatch, joint, key, old_gain, old_db):
    # Isolate the mounting transfer from the platform-specific SDT library.
    # A known 600 Hz sliding velocity represents the legacy working level.
    obs = replace(guided_observation("planar", key, "steel"), joint_submode=joint,
                  mechanism_kind="joint_lugre_and_seal")
    velocity = math.sqrt(2)*10**(old_db/20)/old_gain*np.sin(2*np.pi*600*np.arange(obs.n_samples)/SR)
    def velocity_probe(**kwargs):
        assert kwargs["mat_key"] == key
        return velocity.copy()
    monkeypatch.setattr(renderer, "_call_lugre_c", velocity_probe)
    monkeypatch.setattr(renderer, "_render_modal_impacts", lambda *args, **kw: np.zeros(obs.n_samples))
    signal, _ = renderer.render_stream_window(obs)
    _, center, band, (level, _) = listen_metrics(signal)
    monkeypatch.setattr(
        renderer, "_call_lugre_c", lambda **kwargs: 2.0*velocity)
    doubled, _ = renderer.render_stream_window(obs)
    np.testing.assert_allclose(doubled, 2.0*signal, rtol=1.0e-6)
    assert level < 0.0 and abs(center-600) < 5
    assert band(2000, 12000) < .001


def test_missing_power_meter_keeps_rolling_audible(renderer):
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        row, resources = _rolling_sidecar(folder, "none")
        obs = extract_scene_observation(row, resources, .30)
        signal, _ = renderer.render_stream_window(obs)
        assert not len(obs.power_w_48k) and np.max(abs(signal[int(.20*SR):])) > .004


def test_rolling_power_tracks_motion(renderer):
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        row, resources = _rolling_sidecar(folder, "rolling_dissipation")
        obs = extract_scene_observation(row, resources, .30)
        signal, _ = renderer.render_stream_window(obs)
        assert len(obs.power_w_48k) == obs.n_samples
        assert np.any(signal) and not np.any(signal[obs.power_w_48k == 0.])


def test_cantilever_tip_work_sets_level(renderer, monkeypatch):
    _, signal = _cantilever_render(renderer, monkeypatch)
    tip_peak = .95*np.arctanh(10**(-2.3/20)/.95)
    expected = GLOBAL_MIC_GAIN*.5*tip_peak
    assert np.max(np.abs(signal)) == pytest.approx(expected, rel=1.0e-6)


def test_cantilever_ignores_future_power(renderer, monkeypatch):
    obs, signal = _cantilever_render(renderer, monkeypatch)
    future = obs.power_w_48k.copy()
    future[int(.4*SR):] *= 20
    np.testing.assert_array_equal(signal, renderer.render_stream_window(replace(obs, power_w_48k=future))[0])
