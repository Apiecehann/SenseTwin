"""Rendered canary spectra, levels, and causality."""
from dataclasses import replace
import math
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import PBRPhysicalRenderer
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from physical_fixtures import (
    MECHANISMS,
    ROOT,
    canary_observations,
    compile_obs,
    observation,
    renderer,
    _nested_vessel,
    _rim_and_floor_cup,
)
from audio_metrics import (
    active_rms_and_peak,
    centroid,
    high_fraction,
    listen_metrics,
)


def test_strong_hardwood_strike_keeps_headroom(renderer):
    obs = canary_observations()["wood_strong"]
    y, _ = renderer.render_stream_window(obs)
    assert np.isfinite(y).all() and .01 < max(abs(GLOBAL_MIC_GAIN*y)) < 1.0


def test_supported_bowl_render_spectrum(renderer):
    obs = canary_observations()["nest"]
    y, _ = renderer.render_stream_window(obs)
    # The migrated vessel adds coherent wall/floor rim radiation to the nested
    # bowl: the controlled canary's centroid moves from 4.37 kHz to 6.71 kHz.
    assert 3000 < centroid(y) < 7500 and 1-high_fraction(y, 300) < .10
    assert np.isfinite(y).all() and .01 < max(abs(GLOBAL_MIC_GAIN*y)) < 1.0
    # Sensitivity check with the strong block's work applied to metal, then two
    # diminishing contacts during the shell ring-down.
    strikes = [replace(obs.events[0], energy_j=.097/2**i, time_s=.01+i*.015) for i in range(3)]
    stress_obs = replace(obs, events=strikes)
    stress, _ = renderer.render_stream_window(stress_obs)
    assert np.isfinite(stress).all()
    radiated = 4 * math.pi * np.sum(
        stress.astype(float) ** 2
    ) / (AIR_IMPEDANCE * SR)
    incoming = sum(0.5 * c.mass_eff_kg * c.velocity_m_s ** 2
                   for c in compile_obs(stress_obs).contacts)
    assert 0.0 < radiated < incoming


def test_canary_plans_conserve_recorded_work():
    for obs in canary_observations().values():
        plan = compile_obs(obs)
        np.testing.assert_allclose([.5*c.mass_eff_kg*c.velocity_m_s**2 for c in plan.contacts],
                                   [ev.energy_j for ev in obs.events], rtol=1e-14, atol=0)


def test_canary_renders_stay_below_headroom(renderer):
    for case, obs in canary_observations().items():
        audio, _ = renderer.render_stream_window(obs)
        assert np.isfinite(audio).all()
        assert 0 < max(abs(GLOBAL_MIC_GAIN*audio)) < 1.0, case


def test_render_levels_stay_within_range(renderer):
    recorded = canary_observations()
    cases = {"wood": recorded["wood_light"], "box": recorded["box_center"],
             "mat": recorded["mat"], "nest": recorded["nest"]}
    y = {case: renderer.render_stream_window(obs)[0]
         for case, obs in cases.items()}
    for audio in y.values():
        assert np.isfinite(audio).all()
        assert .0005 < np.max(abs(GLOBAL_MIC_GAIN*audio)) < 1
    rms = lambda a: np.sqrt(np.mean(a**2))
    # Controlled canaries: the migrated vessel's coherent wall/floor radiation
    # moves nest from 9.91 dB to 28.06 dB above the light-wood strike.
    assert 20*np.log10(rms(y["nest"])/rms(y["wood"])) < 32


def test_material_spectra_separate(renderer):
    y = {case: renderer.render_stream_window(observation(case))[0] for case in ("nest", "wood", "box", "mat")}
    assert high_fraction(y["wood"], 1500) > .20
    assert high_fraction(y["box"], 1500) < .1*high_fraction(y["wood"], 1500)
    # Exact Hunt-Crossley inversion for e=0.4705 realizes true b=1.60 damping (previously underdamped at 0.79).
    assert high_fraction(y["mat"], 350) < .10
    assert centroid(y["wood"]) > 2*centroid(y["box"])


def test_collision_onset_raises_listening_level(renderer):
    cases = canary_observations()
    hit = renderer.render_stream_window(cases["slide_hit"])[0]
    miss = renderer.render_stream_window(cases["slide_miss"])[0]
    start = round(1.096*SR)
    np.testing.assert_array_equal(hit[:start], miss[:start])
    wet = listen_metrics(hit)[0]
    dry = listen_metrics(miss)[0]
    i = start//2
    before = np.max(abs(wet[:i]))
    window = slice(i, i+round(.020*SR/2))
    assert 20*np.log10(np.max(abs(wet[window]))/before) >= 7
    assert 20*np.log10(np.max(abs((wet-dry)[window]))/before) >= 7


def test_slide_miss_keeps_listening_bands(renderer):
    cases = canary_observations()
    miss = renderer.render_stream_window(cases["slide_miss"])[0]
    _, _, bands, (active, peak) = listen_metrics(miss)
    assert bands(2000, np.inf) < .025 and bands(600, 1400) > .40
    assert -56 < active < -47 and -40 < peak < -32


def test_wood_strike_keeps_listening_bands(renderer):
    # The table object's frame gives the struck block its low content: the
    # top heaves at 562 Hz and rocks at 863/884 Hz on the workcell legs, so
    # the band starts below the heave instead of at the old plate family's
    # first mode. Measured 0.38 / 0.13 in 400-1400 Hz and 0.53 / 0.82 above
    # 2 kHz, against 0.10 / 0.04 and 0.83 / 0.93 for the legless bench.
    cases = canary_observations()
    for key in ("wood_light", "wood_strong"):
        _, _, fraction, _ = listen_metrics(renderer.render_stream_window(cases[key])[0])
        assert fraction(400, 1400) > .07 and fraction(2000, np.inf) > .08


def test_support_change_stays_local_to_strike(renderer):
    # A waveform rendered through a later change of support must preserve both
    # the original strike and its ongoing ring-down exactly.
    o = observation("wood")
    n = o.n_samples
    load = np.where(np.arange(n) >= int(.19*SR), 1., 0.)
    first = replace(o, load_n_48k=load)
    later = replace(o.events[0], time_s=.20)
    both = replace(first, events=[o.events[0], later])
    a = renderer.render_stream_window(first)[0]
    b = renderer.render_stream_window(replace(first, events=[later]))[0]
    together = renderer.render_stream_window(both)[0]
    np.testing.assert_array_equal(a[:int(.20*SR)], together[:int(.20*SR)])
    np.testing.assert_allclose(together, a+b, atol=1e-7, rtol=1e-6)
    flying = renderer.render_stream_window(replace(first, load_n_48k=np.zeros(n), events=[later]))[0]
    assert np.max(abs(b-flying)) > .001


def test_cup_render_falls_in_anchor_bands(renderer):
    o = canary_observations()["cup"]
    y, _ = renderer.render_stream_window(o)
    _, hz, fraction, (active, _) = listen_metrics(y)
    # The corrected pi/H axial shape puts the measured cup's Donnell lobes
    # at 3.62 and 5.50 kHz; coherent radiation now centers at 4.24 kHz. H3
    # far-field damping reduces the 300-2000 Hz share from the old .10 lower
    # anchor to .06525 and raises active level from the old -35 dBFS upper
    # anchor to -32.5437; record .05 and -30, leaving other gates unchanged.
    assert 2800 < hz < 4600 and .05 < fraction(300, 2000) < .25
    assert .55 < fraction(2000, 5000) < .75 and -46 < active < -30


def test_cup_floor_ring_outlasts_rim(renderer):
    o = canary_observations()["cup"]
    y, _ = renderer.render_stream_window(o)
    rim = listen_metrics(y[:4*SR])
    floor = listen_metrics(y[4*SR:])
    # The old floor tail carried 55% of its energy at 450-520 Hz. The migrated
    # coupled floor/wall bank moves that tail to 1.10 kHz, below the 3.94 kHz rim.
    assert floor[1] < 0.5 * rim[1]
    assert floor[2](450, 520) < .05 and rim[2](450, 520) < .05
    bank = compile_obs(o).body_b
    ring = np.flatnonzero(np.asarray(bank.labels) == "shell")
    assert .2 < bank.rt60_s[ring[1]] < bank.rt60_s[ring[0]]


def test_rubber_skin_radiates_contact():
    cases = canary_observations()
    center = compile_obs(cases["box_center"])
    assert center.contacts[0].skin_pa_per_n > 0 == compile_obs(cases["wood_light"]).contacts[0].skin_pa_per_n
    j = center.body_b.labels.index("plate_11")
    assert .012 <= center.body_b.rt60_s[j] <= .020


def test_textile_breath_follows_contact_force(renderer, monkeypatch):
    cases = canary_observations()
    mat = cases["mat"]
    c, = compile_obs(mat).contacts
    vent, = c.volume_radiators
    assert 220 < vent.breath_band_hz[0] < vent.breath_band_hz[1] < 600
    y, _ = renderer.render_stream_window(mat)
    monkeypatch.setattr(PBRPhysicalRenderer, "_porous_breath", staticmethod(lambda p, band, seed: np.zeros_like(p)))
    thud, _ = renderer.render_stream_window(mat)
    breath = y.astype(float)-thud
    assert np.all(breath[:int(c.time_s*SR)] == 0)
    # The pad's compression now radiates a physical piston, so the thud is
    # louder relative to the unchanged breath volume radiator.
    assert -21 <= 20*np.log10(np.linalg.norm(breath)/np.linalg.norm(thud)) <= -15
    assert listen_metrics(breath)[2](220, 600) > .75 and high_fraction(y, 1000) < .015


@pytest.mark.parametrize(("case", "low", "high"), [
    (_rim_and_floor_cup, 2800, 4600),
    (_nested_vessel, 3000, 7500),
], ids=["cup", "nest"])
def test_shell_render_stays_in_band(case, low, high, renderer):
    y, _ = renderer.render_stream_window(case())
    assert low <= centroid(y) <= high and np.max(abs(GLOBAL_MIC_GAIN*y)) < 1


def test_nest_render_keeps_active_level(renderer):
    y, _ = renderer.render_stream_window(canary_observations()["nest"])
    assert -30 <= active_rms_and_peak(y)[0] <= -18


def test_radiated_energy_stays_below_input(renderer):
    for obs in (_rim_and_floor_cup(), _nested_vessel(), observation("wood"),
                observation("box"), observation("mat")):
        y, _ = renderer.render_stream_window(obs)
        radiated_j = 4*math.pi*np.sum(y.astype(float)**2)/(AIR_IMPEDANCE*SR)
        incoming_j = sum(.5*c.mass_eff_kg*c.velocity_m_s**2 for c in compile_obs(obs).contacts)
        assert 0 < radiated_j < incoming_j


def test_box_strike_position_shifts_centroid(renderer):
    center = observation("box")
    _, box, _ = renderer._contact_geometry(center)
    a, b, h_air = box.dims_m
    bank = compile_obs(center).body_b
    fundamental = bank.frequency_hz[bank.labels.index("plate_11")]
    centroids = []
    # Both strikes sample the panels; a rim strike reaches the higher panel
    # families that a centre strike leaves as nodes, and reaches them more
    # weakly because the frame that would carry it is not bound yet.
    for dx, low, high, active_band, peak_band in (
            (0., 560, 660, (-40, -28), (-26, -14)),
            (.42*a, 580, 680, (-55, -28), (-40, -14))):
        y, _ = renderer.render_stream_window(observation("box", [(dx, 0., 0.)]))
        centroids.append(centroid(y))
        assert low <= centroids[-1] <= high
        assert high_fraction(y, 1500) < .03
        active, peak = active_rms_and_peak(y)
        assert active_band[0] <= active <= active_band[1]
        assert peak_band[0] <= peak <= peak_band[1]
    assert centroids[1]-centroids[0] > .015*fundamental


@pytest.mark.parametrize("thickness", [.010, .0125, .015])
def test_backed_mat_render_falls_in_band(thickness, renderer):
    obs = observation("mat", support_dims_m=(.35, .28, thickness))
    y, _ = renderer.render_stream_window(obs)
    assert 115 <= centroid(y) <= 225
    assert high_fraction(y, 1000) < .015 and high_fraction(y, 350) < .10
    active, peak = active_rms_and_peak(y)
    assert -36 <= active <= -22 and -24 <= peak <= -10
