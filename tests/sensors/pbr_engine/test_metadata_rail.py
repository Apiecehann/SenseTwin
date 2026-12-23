"""Independent rail fixture and measured tap response checks."""
import math

import numpy as np
import pytest

from metadata_fixtures import (
    _rail_group,
    _rail_slab_elastic_modes,
    _rail_tap_contact,
    _rail_tap_observation,
)
from physical_fixtures import renderer as renderer
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR


@pytest.mark.parametrize("spacing", [.17, .20], ids=["170mm", "200mm"])
def test_the_three_object_group_follows_the_rail_fixture(spacing):
    """The assembled bank agrees with the independent Kirchhoff oracle."""
    from rail_reference import (
        MODE_TOLERANCE, first_coupled_hz, first_slab_bending_hz,
    )

    bank = _rail_group(spacing)
    owners = {label.split(":")[0] for label in bank.labels}
    assert owners == {"b.plate", "baseplate.plate", "bench.plate"}
    coupled = first_coupled_hz(spacing)
    assert abs(bank.frequency_hz[0]/coupled-1) <= MODE_TOLERANCE
    slab, edge_modes = _rail_slab_elastic_modes(bank)
    assert edge_modes  # the condensed rim participates in the slab bank
    expected = first_slab_bending_hz(spacing)
    assert abs(min(slab)/expected-1) <= MODE_TOLERANCE


def test_independent_rail_oracle_tracks_spacing_and_line_coupling():
    from rail_reference import (
        Plate, WOOD, first_coupled_hz, first_slab_bending_hz, mode_relative,
    )

    narrow = first_slab_bending_hz(.17)
    wide = first_slab_bending_hz(.20)
    assert narrow > wide  # the slab mode softens as the bearing span grows
    from rail_reference import reference_modes

    historical, _, _ = reference_modes(.17, (12,) * 3, footprint=0.)
    assert historical[0] == pytest.approx(316.013, rel=.02)
    assert first_coupled_hz(.17) < historical[0]
    uncoupled = Plate(WOOD, (.24, .16, .018)).frequency(1, 1)
    assert not mode_relative(uncoupled, first_coupled_hz(.17))


@pytest.mark.parametrize("peak", [25., 37.25, 100.],
                         ids=["sharp", "measured", "soft"])
def test_independent_tukey_pulse_conserves_force_evidence(peak):
    from rail_tap_reference import TapContact, _contact_pulse

    contact = TapContact(.06836, .0035, peak)
    pulse = _contact_pulse(contact)
    assert len(pulse) == math.ceil(contact.duration_s*48000)
    assert pulse.sum()/48000 == pytest.approx(contact.impulse_ns, rel=1e-13)
    assert pulse.min() >= 0.
    assert pulse.max() <= contact.peak_force_n*(1+1e-12)
    if peak <= 2*contact.impulse_ns/contact.duration_s:
        assert pulse.max() == pytest.approx(peak, rel=1e-12)


def test_tap_window_prediction_uses_coherent_pressure():
    from rail_tap_reference import _window_prediction, audio_band_window

    time = np.arange(384)/48000.
    tone = np.sin(2*math.pi*1500*time)
    hz = np.array([300., 900.])
    audible = np.ones(2, dtype=bool)
    coherent = _window_prediction(
        hz, np.vstack((tone, tone)), audible, 0., .004)
    cancelled = _window_prediction(
        hz, np.vstack((tone, -tone)), audible, 0., .004)
    assert coherent["frequency_hz"] == pytest.approx(1500.)
    assert coherent["max_240hz_pct"] == pytest.approx(
        audio_band_window(2*tone[:192])["max_240hz_pct"])
    assert cancelled == {"frequency_hz": None, "max_240hz_pct": None}


def _assert_tap_windows(hit, expected, tapered):
    """Compare measured windows with the coherent independent prediction."""
    from rail_reference import mode_relative

    for name in ("attack", "body", "tail"):
        assert mode_relative(hit[name]["spectral_peak_hz"],
                             expected[name]["frequency_hz"])
    for name in ("attack", "body"):
        measured = hit["peak_relative_hann"][name]["spectral_peak_hz"]
        assert mode_relative(measured, tapered[name]["spectral_peak_hz"])
    assert hit["peak_relative_hann"]["attack"]["max_240hz_pct"] == (
        pytest.approx(tapered["attack"]["max_240hz_pct"], abs=2.))
    _assert_retention(hit, expected)


def _assert_retention(hit, expected):
    from rail_reference import modal_gamma

    for name in ("body", "tail"):
        assert hit[name]["max_240hz_pct"] == pytest.approx(
            expected[name]["max_240hz_pct"], abs=3.)
    gamma = modal_gamma(expected["body"]["frequency_hz"])
    floor = hit["peak_dbfs"]-8.685889638*gamma*.08-32
    assert hit["tail"]["rms_dbfs"] >= floor


def _single_tap_hit(renderer, spacing=.17):
    """Render the measured rail bank with the original two-body contact law."""
    from scripts.measure_single_tap import measure
    from rail_tap_reference import audio_band_window

    obs, event = _rail_tap_observation(spacing)
    y, _ = renderer.render_stream_window(obs)
    hit = measure(y, SR, event.time_s)
    onset = round(event.time_s*SR)
    attack = y[onset:onset+round(.008*SR)]
    peak = onset+int(np.argmax(abs(y[onset:onset+round(.008*SR)])))
    tapered = y[peak:peak+round(.008*SR)]
    hit["attack"]["spectral_peak_hz"] = audio_band_window(
        attack, low_hz=200.)["spectral_peak_hz"]
    hit["peak_relative_hann"]["attack"]["spectral_peak_hz"] = (
        audio_band_window(
            tapered, taper=True, low_hz=200.)["spectral_peak_hz"])
    return hit


@pytest.mark.parametrize("spacing", [.17, .20], ids=["170mm", "200mm"])
def test_single_tap_envelope_decays_cleanly(renderer, spacing):
    """Decay agrees with independent material loss and retains its mode."""
    from rail_reference import rail_decay_predicate
    from rail_tap_reference import (
        dominant_tap_hann_windows, dominant_tap_settling_ms,
        dominant_tap_windows,
    )

    hit = _single_tap_hit(renderer, spacing)
    contact = _rail_tap_contact(renderer, spacing)
    expected = dominant_tap_windows(spacing, contact)
    tapered = dominant_tap_hann_windows(spacing, contact)
    settling = dominant_tap_settling_ms(spacing, contact)
    assert rail_decay_predicate(
        hit, expected["body"]["frequency_hz"], expected_ms=settling)
    _assert_tap_windows(hit, expected, tapered)
    assert -60 < hit["peak_dbfs"] < -10


@pytest.mark.parametrize("spacing", [.17, .20], ids=["170mm", "200mm"])
def test_single_tap_attack_is_midband_weighted(renderer, spacing):
    """Attack, body and tail stay on the independently predicted mode."""
    from rail_reference import mode_relative
    from rail_tap_reference import (
        dominant_tap_hann_windows, dominant_tap_windows,
    )

    hit = _single_tap_hit(renderer, spacing)
    contact = _rail_tap_contact(renderer, spacing)
    expected = dominant_tap_windows(spacing, contact)
    expected_tapered = dominant_tap_hann_windows(spacing, contact)
    assert mode_relative(hit["attack"]["spectral_peak_hz"],
                         expected["attack"]["frequency_hz"])
    assert mode_relative(
        hit["peak_relative_hann"]["attack"]["spectral_peak_hz"],
        expected_tapered["attack"]["spectral_peak_hz"])
    assert hit["attack"]["edge_pct"] <= 2
    measured_tapered = hit["peak_relative_hann"]["attack"]
    assert measured_tapered["max_240hz_pct"] == pytest.approx(
        expected_tapered["attack"]["max_240hz_pct"], abs=2.)
    for name in ("body", "tail"):
        assert mode_relative(hit[name]["spectral_peak_hz"],
                             expected[name]["frequency_hz"])
