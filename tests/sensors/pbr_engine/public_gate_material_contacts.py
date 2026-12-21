"""Authored material fixtures and public renderer contact regression gates."""
from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.signal import resample_poly

from audio_metrics import playback

from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.kernels.soft_packets import (
    band_pulse,
)
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    radiated_energy,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material,
)


def active():
    t = np.arange(2*SR)/SR
    return (t > .15) & (t < 1.8)


def _pair_mu(primary, secondary):
    first = resolve_si_material(primary).mu_dynamic
    second = resolve_si_material(secondary).mu_dynamic
    return math.sqrt(first*second)


def material_fixture(kind, primary, secondary, dims, **fields):
    """Declare authored materials, geometry and their SI friction prior."""
    return CausalSceneObservation(
        kind, 2., 2*SR, 648, primary_material=primary,
        secondary_material=secondary, contact_mu=_pair_mu(primary, secondary),
        specimen_dims_m=dims, **fields)


def diagnostic_metrics(audio):
    """Listening-band metrics; legacy active RMS remains diagnostic only."""
    audio = playback(audio)
    mono = resample_poly(audio.astype(float), 1, 2)
    freq = np.fft.rfftfreq(len(mono), 2/SR)
    power = abs(np.fft.rfft(mono))**2
    center = np.average(freq, weights=power)

    def fraction(lo, hi):
        selected = (freq >= lo) & (freq < hi)
        return power[selected].sum()/power.sum()

    peak = 20*np.log10(np.max(np.abs(audio)))
    rms = 20*np.log10(np.sqrt(np.mean(audio.astype(float)**2)))
    return center, fraction, (rms, peak)


def _input_work(obs):
    events = sum(event.energy_j for event in obs.events)
    return float(np.sum(obs.power_w_48k)/SR + events)


def assert_work_bounded(audio, obs):
    assert np.all(np.isfinite(audio))
    assert radiated_energy(audio) <= _input_work(obs)*(1. + 1.e-12)


def _silent_after_work(y, gate):
    assert not np.any(y[~gate])


def _sheet_tail(y, gate):
    # The paper bed is the longest pulse across these sheet fixtures.
    stop = np.flatnonzero(gate)[-1] + 1
    end = stop + len(band_pulse((400, 3400), SR))
    assert np.any(y[stop:end])
    assert not np.any(y[end:])


def _decays_after_work(y, gate):
    # Stored pressure or shell strain can decay briefly after work stops.
    assert np.max(np.abs(y[-1200:])) < 1.e-6


def _causal_prefix(y, gate):
    assert not np.any(y[:np.flatnonzero(gate)[0]])


CONTINUUM_CASES = [
    ("paper_tear", "paper", "cardboard", (.22, .18, .00012),
     .008, False, (1800, 3000), _sheet_tail),
    ("paper_tear", "paper", "cardboard", (.22, .18, .00012),
     .010, True, (2000, 3300), _sheet_tail),
    ("polymer_crinkle", "thin_polymer_shell", "thin_polymer_shell",
     (.22, .18, .00035), .008, False, (4500, 7000), _decays_after_work),
    ("adhesive_peel", "adhesive_tape", "cardboard", (.22, .18, .00012),
     .008, False, (2400, 3600), _sheet_tail),
    ("open_cell_foam", "open_cell_foam", "hardwood", (.055, .055, .055),
     .006, False, (1400, 2200), _decays_after_work),
    ("yarn_creak", "braided_rope", "fabric", (.06, .04, .04),
     .0025, False, (550, 1500), _silent_after_work),
]
CONTINUUM_IDS = [
    "paper-tear", "paper-tear-snaps", "polymer-crinkle",
    "adhesive-peel", "open-cell-foam", "yarn-creak",
]


def _continuum_observation(case):
    sub, primary, secondary, dims, watts, tears, _, _ = case
    events = []
    if tears:
        events = [DiscreteStrikeEvent(x, .00038, .28, .0001)
                  for x in np.arange(.17, 1.8, .22)]
    fields = {"power_w_48k": watts*active(), "events": events,
              "soft_submode": sub}
    channels = {
        "open_cell_foam": {"flow_mod_48k": active().astype(float)},
        "yarn_creak": {"slip_speed_48k": .03*active()},
    }
    fields.update(channels.get(sub, {}))
    return material_fixture(
        "soft_deform_fracture", primary, secondary, dims, **fields)


@pytest.mark.parametrize("case", CONTINUUM_CASES, ids=CONTINUUM_IDS)
def test_continuum_render_matches_submode_signature(renderer, case):
    sub, _, _, _, _, _, centroid, tail = case
    gate = active()
    obs = _continuum_observation(case)
    y, meta = renderer.render_stream_window(obs)
    center, _, (_, peak) = diagnostic_metrics(y)
    assert centroid[0] < center < centroid[1]
    assert peak < -2
    _causal_prefix(y, gate)
    tail(y, gate)
    assert_work_bounded(y, obs)
    if "micro_snaps" in meta:
        assert 100 < meta["micro_snaps"] < 810


def test_future_tear_changes_post_onset_audio(renderer):
    case = CONTINUUM_CASES[0]
    obs = _continuum_observation(case)
    base = renderer.render_stream_window(obs)[0]
    ev = DiscreteStrikeEvent(.9, .00038, .28, .0001)
    y = renderer.render_stream_window(replace(obs, events=[ev]))[0]
    louder = renderer.render_stream_window(
        replace(obs, events=[replace(ev, energy_j=.0038)]))[0]
    k = round(ev.time_s*SR)
    np.testing.assert_array_equal(y[:k], base[:k])
    assert np.max(abs(louder[k:k+240])) > np.max(abs(y[k:k+240]))


def test_continuum_submode_centroids_are_ordered(renderer):
    order = ["yarn_creak", "open_cell_foam", "paper_tear",
             "adhesive_peel", "polymer_crinkle"]
    centers = {}
    for case in CONTINUUM_CASES:
        if case[5]:
            continue
        y, _ = renderer.render_stream_window(_continuum_observation(case))
        centers[case[0]] = diagnostic_metrics(y)[0]
    values = [centers[submode] for submode in order]
    assert np.all(np.diff(values) > 0)


def _rolling_observation(watts, speed):
    span = .35
    table_dims = (span, .65*span, .035*span)
    return material_fixture(
        "solid_sphere_roll_collide", "wood_medium", "hardwood",
        (.06, .06, .06), mass_kg=.142, rolling_radius_m=.03,
        table_dims_m=table_dims, load_n_48k=1.39*active(),
        power_w_48k=watts*active(), travel_speed_48k=speed*active())


@pytest.mark.parametrize(
    "watts, speed", [(.0051, .067), (.0017, .44)],
    ids=["low-speed", "high-speed"])
def test_low_traction_roll_matches_quiet_band(renderer, watts, speed):
    gate = active()
    obs = _rolling_observation(watts, speed)
    signal, _ = renderer.render_stream_window(obs)
    center, fraction, (_, peak) = diagnostic_metrics(signal)
    assert 250 < center < 650 and fraction(250, 650) > .5
    assert peak < -24
    _causal_prefix(signal, gate)
    _decays_after_work(signal, gate)
    assert_work_bounded(signal, obs)
    half = renderer.render_stream_window(
        replace(obs, power_w_48k=.5*obs.power_w_48k))[0]
    quarter = renderer.render_stream_window(
        replace(obs, power_w_48k=.25*obs.power_w_48k))[0]
    assert np.linalg.norm(signal) > np.linalg.norm(half) > 0
    assert np.linalg.norm(half) > np.linalg.norm(quarter) > 0
    unpowered = renderer.render_stream_window(
        replace(obs, power_w_48k=np.zeros(obs.n_samples)))[0]
    assert not np.any(unpowered)


@pytest.mark.parametrize(
    "sub, a, b, band",
    [("spatula", "aluminum", "steel", (1800, 3200)),
     ("soft_wipe", "soft_foam", "porcelain", (900, 1800))],
    ids=["spatula", "soft-wipe"])
def test_low_load_guided_contact_stays_quiet(renderer, sub, a, b, band):
    gate = active()
    power = _pair_mu(a, b)*3.*.03*gate
    # None selects the production stock fallback. Supplying its computed
    # dimensions instead selects spatial renewal and retunes this low-speed
    # contact, so the public-entry band contract uses the fallback path.
    obs = material_fixture(
        "planar_guided_slide", a, b, None,
        slide_submode=sub, load_n_48k=3.*gate, power_w_48k=power,
        slip_speed_48k=.03*gate)
    signal, _ = renderer.render_stream_window(obs)
    center, fraction, (_, peak) = diagnostic_metrics(signal)
    assert band[0] < center < band[1]
    assert 0 < fraction(250, 650) < .25
    assert peak < 0
    _causal_prefix(signal, gate)
    _decays_after_work(signal, gate)
    assert_work_bounded(signal, obs)
    half = renderer.render_stream_window(
        replace(obs, power_w_48k=.5*obs.power_w_48k))[0]
    assert np.sum(half.astype(float)**2) == pytest.approx(
        .5*np.sum(signal.astype(float)**2), rel=1.e-5)
    unpowered = renderer.render_stream_window(
        replace(obs, power_w_48k=np.zeros(obs.n_samples)))[0]
    assert not np.any(unpowered)
