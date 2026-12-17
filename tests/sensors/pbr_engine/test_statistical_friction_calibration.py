"""Source-energy calibration, linear pressure and retarded microphones."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, C_AIR,
)
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction import (
    StatisticalFrictionRenderer,
)
from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction_energy as energy,
    statistical_friction_texture as texture_module,
)
from tests.sensors.pbr_engine.test_statistical_friction import (
    OBJECTS, _chunk, _row,
)


def _listener(position):
    return SimpleNamespace(receiver_at=lambda t: np.asarray(position))


def _rendered(power=None, load=1.0, speed=0.1, listeners=None):
    row = _row(power=power, load=load, speed=speed)
    chunk = _chunk((row,))
    pcm = np.zeros((24000, 1))
    renderer = StatisticalFrictionRenderer(OBJECTS, listeners=listeners)
    renderer.render_chunk(chunk, pcm)
    return pcm[:, 0], renderer.meta["energy"]["pair_energy"][0]


def test_pressure_is_linear_in_measured_friction_power():
    baseline, row = _rendered(speed=1.0)
    stronger, strong_row = _rendered(speed=4.0)
    np.testing.assert_allclose(stronger, 2.0 * baseline, rtol=1.e-12,
                               atol=1.e-12)
    assert strong_row["eta"] == pytest.approx(row["eta"])
    assert row["pressure_provenance"] == "CompiledSlidePlan.texture_branch"


def test_texture_pressure_is_zero_mean_with_unity_variance():
    audio, _ = _rendered()
    assert abs(np.mean(audio)) < 0.02 * np.std(audio)
    assert np.std(audio) > 0.0
    assert np.max(np.abs(audio)) > 2.0 * np.std(audio)


def test_microphones_do_not_change_source_energy_or_source_pressure():
    near = _listener((0.0, 0.0, 1.02))
    far = _listener((0.0, 0.0, 2.02))
    _, source = _rendered(listeners=(near,))
    near_audio, near_row = _rendered(listeners=(near,))
    far_audio, far_row = _rendered(listeners=(far,))
    assert near_row["R_tex"] == pytest.approx(source["R_tex"])
    assert far_row["R_tex"] == pytest.approx(source["R_tex"])
    assert not np.array_equal(near_audio, far_audio)
    assert near_row["listener_diagnostic"]["listener_total_j"] > 0.0


def test_source_energy_is_plan_efficiency_times_captured_work():
    _, row = _rendered()
    assert row["W_captured"] == pytest.approx(0.001 * 0.5)
    assert row["R_tex"] == pytest.approx(row["eta"] * row["W_captured"])
    assert row["A_tex"] == pytest.approx(row["R_tex"])
    assert row["W_unradiated"] == pytest.approx(
        row["W_allowance"] - row["R_tex"])


def test_listener_cross_terms_are_diagnostic_only():
    listener = _listener((0.0, 0.0, 1.02))
    rows = (_row(end=0.25), _row(start=0.25, end=0.5))
    renderer = StatisticalFrictionRenderer(OBJECTS, listeners=(listener,))
    pcm = np.zeros((24000, 1))
    renderer.render_chunk(_chunk(rows), pcm)
    row = renderer.meta["energy"]["pair_energy"][0]
    assert row["R_tex"] == pytest.approx(row["eta"] * row["W_captured"])
    assert "listener_cross_j" in row["listener_diagnostic"]
    assert row["listener_diagnostic"]["listener_total_j"] > 0.0


def test_listener_cross_term_uses_only_the_shared_boundary_sample():
    diagnostic = energy.ListenerEnergyDiagnostic()
    sample_rate = 48000
    scale = 4.0 * np.pi / (AIR_IMPEDANCE * sample_rate)
    diagnostic.add(np.array([[1.0], [2.0]]), sample_rate)
    measured = diagnostic.add(np.array([[3.0], [4.0]]), sample_rate)
    assert measured["self_j"] == pytest.approx(scale * 25.0 / 2.0)
    assert measured["cross_j"] == pytest.approx(scale * 12.0 / 2.0)
    assert measured["total_j"] == pytest.approx(scale * 42.0 / 4.0)
    assert diagnostic.previous.shape == (1, 1)


def test_no_microphone_energy_cap_or_pre_delivery_tanh_clip(monkeypatch):
    renderer = StatisticalFrictionRenderer(OBJECTS)
    monkeypatch.setattr(texture_module, "texture_window", lambda *a, **k:
                        np.full(96000 + 24000, 1.e6))
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.statistical_friction."
        "texture_window", lambda *a, **k: np.full(96000 + 24000, 1.e6))
    pcm = np.zeros((24000, 1))
    renderer.render_chunk(_chunk((_row(),)), pcm)
    assert np.max(np.abs(pcm)) > 100.0
    assert "energy_scale_caps" not in renderer.meta["energy"]["pair_energy"][0]


def test_radiated_pcm_energy_averages_identical_microphone_channels():
    samples = np.array((1.0, -2.0, 3.0, -4.0))
    sample_rate = 48000
    expected = (4.0 * np.pi / (AIR_IMPEDANCE * sample_rate)
                * np.sum(samples ** 2))
    assert energy.radiated_pcm_energy(samples, sample_rate) == (
        pytest.approx(expected))
    assert energy.radiated_pcm_energy(samples[:, None], sample_rate) == (
        pytest.approx(expected))
    assert energy.radiated_pcm_energy(
        np.column_stack((samples, samples)), sample_rate) == (
            pytest.approx(expected))


def test_microphone_distance_sets_retarded_delay_and_inverse_amplitude():
    sr = 48000
    waveform = np.arange(12000, dtype=float) / 12000.0
    near = texture_module.microphone_phase(
        waveform, 0, (0.0, 0.0, 0.0), _listener((1.0, 0.0, 0.0)), sr)
    far = texture_module.microphone_phase(
        waveform, 0, (0.0, 0.0, 0.0), _listener((2.0, 0.0, 0.0)), sr)
    indices = np.arange(len(waveform))
    expected_near = np.interp(indices - sr / C_AIR, indices, waveform)
    expected_far = np.interp(
        indices - 2.0 * sr / C_AIR, indices, waveform) / 2.0
    np.testing.assert_allclose(near[200:], expected_near[200:], atol=1.e-12)
    np.testing.assert_allclose(far[200:], expected_far[200:], atol=1.e-12)
    assert not np.array_equal(near, far)


def test_moving_source_uses_fractional_retarded_pose():
    sr = 48000
    observed = []

    def source(times):
        observed.append(np.asarray(times).copy())
        return np.column_stack((10.0 * times, np.zeros(len(times)),
                                np.ones(len(times))))

    listener = _listener((0.0, 0.0, 0.0))
    texture_module.microphone_phase(
        np.ones(4096), 0, source, listener, sr)
    retarded = observed[-1]
    current = np.arange(4096) / sr
    assert np.all(retarded < current)
    assert np.any(retarded != np.floor(retarded * sr) / sr)
    assert np.all(np.isfinite(retarded))


def test_propagation_beyond_bounded_context_is_rejected():
    renderer = StatisticalFrictionRenderer(
        OBJECTS, listeners=(_listener((0.0, 0.0, 2000.0)),))
    with pytest.raises(ValueError, match="bounded context"):
        renderer.render_chunk(_chunk((_row(),)), np.zeros((24000, 1)))
