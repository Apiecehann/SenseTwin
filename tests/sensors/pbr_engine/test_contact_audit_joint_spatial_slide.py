import json
import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from physical_fixtures import renderer

def _joint_capture(tmp_path, channel, unit):
    """An extractor frame with a driver meter and a side-car velocity file."""
    t = np.arange(20)/100
    driver, joint = tmp_path/"meter.npz", tmp_path/"joint.npz"
    work = np.zeros(len(t))
    work[4] = .00016
    np.savez(driver, times=t, duration_s=.2, video_sha256="current",
             power_w=np.full_like(t, .01), event_energy_j=work)
    row = dict(driver=driver, joint_npz_path=joint,
               scene_channels=[("joint", (channel,))])
    roots = dict(canonical=tmp_path, contacts=tmp_path)
    meta = dict(fps=100., video_sha256="current", unit=unit, radius_m=.013)

    def load(values, **fields):
        np.savez(joint, signed_velocity=values,
                 metadata=json.dumps(dict(meta, **fields)))
        return extract_scene_observation(row, roots, .2)

    return t, work, load


@pytest.mark.parametrize(
    "unit,channel,sub,expected",
    [("rad/s", "metal thread", "screw_thread", .0013),
     ("m/s", "mortise key", "mortise_lock", .1)],
    ids=["screw-thread", "mortise-key"])
def test_joint_velocity_converts_to_slip_by_unit(tmp_path, unit, channel, sub,
                                                 expected):
    _, _, load = _joint_capture(tmp_path, channel, unit)
    aligned = load(np.full(20, .1))
    assert max(aligned.slip_speed_48k) == pytest.approx(expected, rel=1e-6)
    assert aligned.joint_submode == sub


def test_screw_thread_keeps_its_sidecar_identity(tmp_path):
    t, _, load = _joint_capture(tmp_path, "metal thread", "rad/s")
    aligned = load(np.full(20, .1))
    assert aligned.joint_radius_m == .013
    assert aligned.events[0].time_s == t[4]


@pytest.mark.parametrize("unit,channel,sub",
                         [("rad/s", "metal thread", "screw_thread"),
                          ("m/s", "mortise key", "mortise_lock")],
                         ids=["screw-thread", "mortise-key"])
def test_mismatched_joint_recording_falls_back_to_the_meter(
        tmp_path, unit, channel, sub):
    t, work, load = _joint_capture(tmp_path, channel, unit)
    aligned = load(np.full(20, .1))
    for mismatch in (load(np.ones(70)),
                     load(np.ones(20), video_sha256="older")):
        assert mismatch.joint_submode == sub
        assert np.any(mismatch.power_w_48k)
        assert mismatch.events[0].time_s == t[4]
        assert mismatch.events[0].energy_j == work[4]
        assert not np.array_equal(aligned.slip_speed_48k,
                                  mismatch.slip_speed_48k)


def test_delivery_taper_ends_at_zero(tmp_path):
    import soundfile as sf
    from scripts.render_sonic_bench_pbr import write_pcm16_atomic
    x = np.full(4800, .25)
    output = tmp_path/"cut.wav"
    write_pcm16_atomic(x, output, editorial_end_taper=True)
    y = sf.read(output)[0][:, 0]
    assert np.all(x == .25) and y[-1] == 0.
    np.testing.assert_array_equal(y[:-864], x[:-864])
    assert np.all(np.diff(y[-864:]) <= 0.)
    x[-1] = 0.
    write_pcm16_atomic(x, output, editorial_end_taper=True)
    np.testing.assert_array_equal(sf.read(output)[0][:, 0], x)


@pytest.mark.parametrize("n,tapered",
                         [(1, True), (95, True), (400, False),
                          (2400, False)],
                         ids=["one-sample", "short", "long", "full"])
def test_delivery_cut_spares_the_engine_array(tmp_path, n, tapered):
    import soundfile as sf
    from scripts.render_sonic_bench_pbr import write_pcm16_atomic
    x = np.full(4800, .25)
    output = tmp_path/"cut.wav"
    write_pcm16_atomic(x, output)
    physical = sf.read(output, dtype="int16")[0]
    for taper in (False, tapered):
        write_pcm16_atomic(x[:n], output, editorial_end_taper=taper)
        np.testing.assert_array_equal(physical[:n],
                                      sf.read(output, dtype="int16")[0])


def _guided_slide(m, surface, dims, target, mass):
    """A long guided slide of one stock pair over a target plate."""
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
    )
    n = 12000
    return CausalSceneObservation(
        "planar_guided_slide", n/SR, n, 17, primary_material=m,
        contact_mu=.35,
        secondary_material=surface, primary_shape="solid_block",
        secondary_shape="flat_plate", primary_dims_m=dims,
        secondary_dims_m=target, specimen_dims_m=dims, mass_kg=mass,
        target_mass_kg=.7, scene_bodies={"specimen": {"dims_m": dims}},
        slip_speed_48k=np.linspace(.02, .12, n),
        load_n_48k=np.linspace(.5, 6., n))


# Cover both similar stock pairs and distinct interface/receiver sizes.
_SLIDE_CASES = [
    lambda: _guided_slide("hardwood", "wood_medium", (.08, .05, .02),
                          (.3, .25, .008), .12),
    lambda: _guided_slide("mineral_stone", "hardwood", (.014, .009, .06),
                          (.21, .16, .003), .018),
    lambda: _guided_slide("soft_foam", "porcelain", (.1, .07, .012),
                          (.38, .28, .009), .025),
    lambda: _guided_slide("wood_medium", "wood_medium", (.06, .06, .06),
                          (.28, .28, .02), .15),
    lambda: _guided_slide("wood_medium", "wood_medium", (.06, .06, .04),
                          (1.2, .8, .05), .093),
    lambda: _guided_slide("wood_medium", "steel", (.06, .06, .06),
                          (.24, .30, .0205), .14),
    lambda: _guided_slide("aluminum", "steel", (.06, .06, .06),
                          (.28, .28, .02), .15),
    lambda: _guided_slide("steel", "wood_medium", (.02, .02, .08),
                          (.28, .30, .02), .063),
    lambda: _guided_slide("aluminum", "steel", (.06, .07, .062),
                          (.28, .30, .02), .047),
    lambda: _guided_slide("brush_bristle", "steel", (.102, .025, .11),
                          (.138, .234, .03), .050),
]

_SLIDE_IDS = [
    "hardwood-on-wood", "stone-on-hardwood", "foam-on-porcelain",
    "wood-on-wood-cube", "wood-on-wood-table", "wood-on-steel",
    "aluminum-on-steel", "steel-on-wood", "aluminum-blade-on-steel",
    "bristle-on-steel",
]


@pytest.mark.parametrize("case", _SLIDE_CASES, ids=_SLIDE_IDS)
def test_spatial_slide_trace_spends_only_its_credit(renderer, case,
                                                     monkeypatch):
    from scipy.signal import welch

    obs = case()
    calls = []
    original = renderer._principled_slide

    def capture(scene, plan, speed, power, *args, **kwargs):
        pressure = original(scene, plan, speed, power, *args, **kwargs)
        calls.append((scene, plan, speed, power, args, kwargs,
                      pressure.copy()))
        return pressure

    monkeypatch.setattr(renderer, "_principled_slide", capture)
    pcm, _ = renderer.render_stream_window(obs)
    scene, plan, speed, power, args, kwargs, pressure = calls[0]
    gained = GLOBAL_MIC_GAIN*pressure.astype(float)
    expected = np.clip(gained.astype(np.float32), -1., 1.)
    np.testing.assert_array_equal(pcm, expected)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert np.max(np.abs(pcm)) <= 1.
    assert 0. < np.max(np.abs(pcm))
    assert np.mean(pcm == 0) < .01

    half = original(scene, plan, speed, .5*power, *args, **kwargs)
    np.testing.assert_allclose(
        half, pressure/math.sqrt(2), rtol=1e-12, atol=1e-12)

    metered = replace(scene, power_w_48k=power)
    finalized, meta = renderer._finalize_pressure(pressure, metered)
    np.testing.assert_array_equal(finalized, pcm)
    budget = meta["pressure_budget"]
    assert budget["clipped"] == bool(np.any(np.abs(gained) >= 1.))
    source_energy = 4*math.pi*np.sum(pressure**2)/(AIR_IMPEDANCE*SR)
    pcm_energy = 4*math.pi*np.sum(
        (pcm.astype(float)/GLOBAL_MIC_GAIN)**2)/(AIR_IMPEDANCE*SR)
    assert budget["source_reference_energy_j"] == pytest.approx(
        pcm_energy, rel=1e-15)
    assert budget["credited_work_j"] == pytest.approx(
        np.sum(power)/SR, rel=1e-15)
    assert 0. < source_energy <= budget["credited_work_j"]*(1+1e-12)

    texture = original(
        scene, replace(plan, structural_share=0., click_share=0.),
        speed, power, *args, **kwargs)
    freq, psd = welch(texture, SR, nperseg=2048)
    assert freq[psd.argmax()] >= 50
    assert psd[freq < 50].sum() < .05*psd.sum()

    j = 5739
    prefix = replace(obs, duration_s=j/SR, n_samples=j,
                     load_n_48k=obs.load_n_48k[:j],
                     slip_speed_48k=obs.slip_speed_48k[:j])
    prefix_pcm, _ = renderer.render_stream_window(prefix)
    np.testing.assert_array_equal(prefix_pcm, pcm[:j])


@pytest.mark.parametrize("case", _SLIDE_CASES, ids=_SLIDE_IDS)
def test_spatial_slide_trace_is_prefix_exact(renderer, case):
    obs = case()
    y = renderer.render_stream_window(obs)[0]
    j = 5739
    prefix = replace(obs, duration_s=j/SR, n_samples=j,
                     load_n_48k=obs.load_n_48k[:j],
                     slip_speed_48k=obs.slip_speed_48k[:j])
    np.testing.assert_array_equal(y[:j], renderer.render_stream_window(prefix)[0])


@pytest.mark.parametrize("case", _SLIDE_CASES, ids=_SLIDE_IDS)
def test_spatial_slide_texture_stays_above_50_hz(renderer, case):
    from scipy.signal import welch
    obs = case()
    a, b, _ = renderer._contact_geometry(obs)
    plan = compile_two_body_slide_plan(
        material(obs.primary_material), material(obs.secondary_material),
        a, b, obs.contact_mu, guided=True, smooth_patch=True)
    direct = renderer._principled_slide(
        obs, replace(plan, structural_share=0., click_share=0.),
        obs.slip_speed_48k,
        obs.contact_mu*obs.load_n_48k*obs.slip_speed_48k, obs.seed)
    freq, texture = welch(direct, SR, nperseg=2048)
    assert freq[texture.argmax()] >= 50
    assert texture[freq < 50].sum() < .05*texture.sum()


def test_distinct_stock_pairs_give_distinct_spectra(renderer):
    from scipy.signal import welch
    spectra = []
    for case in _SLIDE_CASES:
        y = renderer.render_stream_window(case())[0]
        sp = welch(y, SR, nperseg=2048)[1]
        spectra.append(sp/np.linalg.norm(sp))
    cosines = (np.asarray(spectra) @ np.asarray(spectra).T)[
        np.triu_indices(len(spectra), 1)]
    # A coherent panel keeps only the lobes with a net volume velocity, so
    # slides on similar stock share slightly more of their spectrum.
    assert len(cosines) == 45 and np.mean(cosines) < .40
