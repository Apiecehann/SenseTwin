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


def test_realized_pressure_energy_is_distinct_from_expectation():
    audio, row = _rendered()
    assert row["W_captured"] == pytest.approx(0.001 * 0.5)
    prediction = row["eta"] * row["W_captured"]
    assert row["expected_radiation_j"] == pytest.approx(prediction)
    actual = 4 * np.pi * np.sum(audio ** 2) / (AIR_IMPEDANCE * 48000)
    assert row["R_tex"] == pytest.approx(actual, rel=1.e-12, abs=0.)
    assert row["R_tex"] != pytest.approx(prediction, rel=1.e-6, abs=0.)
    assert row["statistical_loss_j"] is None
    assert row["energy_balance_residual_j"] is None


def test_listener_cross_terms_are_diagnostic_only():
    listener = _listener((0.0, 0.0, 1.02))
    rows = (_row(end=0.25), _row(start=0.25, end=0.5))
    renderer = StatisticalFrictionRenderer(OBJECTS, listeners=(listener,))
    pcm = np.zeros((24000, 1))
    renderer.render_chunk(_chunk(rows), pcm)
    row = renderer.meta["energy"]["pair_energy"][0]
    assert row["R_tex"] > 0.
    assert "listener_cross_j" in row["listener_diagnostic"]
    assert row["listener_diagnostic"]["listener_total_j"] > 0.0


def test_adjacent_samples_do_not_generate_interference():
    diagnostic = energy.ListenerEnergyDiagnostic()
    sample_rate = 48000
    scale = 4.0 * np.pi / (AIR_IMPEDANCE * sample_rate)
    diagnostic.add(np.array([[1.0], [2.0]]), sample_rate)
    measured = diagnostic.add(np.array([[3.0], [4.0]]), sample_rate)
    assert measured["self_j"] == pytest.approx(scale * 25.0)
    assert measured["cross_j"] == 0.
    assert measured["total_j"] == pytest.approx(scale * 30.0)


def test_overdriven_source_fails_without_changing_signal(monkeypatch):
    renderer = StatisticalFrictionRenderer(OBJECTS)
    values = np.full(96000 + 24000, 1.e6)
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.statistical_friction."
        "texture_window", lambda *a, **k: values)
    pcm = np.zeros((24000, 1))
    for _ in range(2):
        with pytest.raises(ValueError, match="exceeds captured"):
            renderer.render_chunk(_chunk((_row(),)), pcm)
    np.testing.assert_array_equal(values, 1.e6)
    np.testing.assert_array_equal(pcm, 0.)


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


def test_disjoint_windows_count_only_owned_source_samples(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import statistical_friction
    from sensetwin.sensors.audio.pbr_engine.render.metrics import (
        MetricsReducer,
    )
    from sensetwin.sensors.audio.pbr_engine.render.renderer import (
        PBRPhysicalRenderer,
    )
    from scripts.benchmark_sonic_collide_impacts import physical_checks

    def texture(seed, start, stop, *args, **kwargs):
        values = np.full(stop - start, 2.)
        values[:96000] = 1.e6
        return values

    monkeypatch.setattr(statistical_friction, "texture_window", texture)
    source = StatisticalFrictionRenderer(OBJECTS)
    pcm = np.zeros((24000, 1))
    for start in (0, 12000):
        stop = start + 12000
        row = _row(start=start / 48000, end=stop / 48000)
        source.render_chunk(_chunk((row,), start, stop), pcm)
    measured = 4 * np.pi * np.sum(pcm ** 2) / (AIR_IMPEDANCE * 48000)
    row = source.meta["energy"]["pair_energy"][0]
    assert measured == pytest.approx(row["R_tex"], rel=1.e-12, abs=0.)
    assert measured == pytest.approx(
        row["listener_diagnostic"]["listener_total_j"], rel=1.e-12, abs=0.)
    assert measured == pytest.approx(
        4. * row["expected_radiation_j"], rel=1.e-12, abs=0.)
    renderer = object.__new__(PBRPhysicalRenderer)
    renderer._ensure_stream_state()
    renderer._accumulate_energy(source.meta)
    renderer._accumulate_energy(source.meta)
    metrics = MetricsReducer()
    metrics.add(pcm.T, 0, energy=renderer._stream_energy)
    report = metrics.as_dict()
    assert report["statistical_radiated_j"] == pytest.approx(
        measured, rel=1.e-12, abs=0.)
    assert report["statistical_balance_residual_j"] is None
    assert report["statistical_loss_j"] is None
    check = "statistical_radiation_funded"
    assert physical_checks({"metrics": report}, {})[check]
    report["statistical_radiated_j"] = report["statistical_captured_j"] * 2
    assert not physical_checks({"metrics": report}, {})[check]


def test_changed_expectation_cannot_influence_pressure(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import statistical_friction

    baseline, normal = _rendered()
    monkeypatch.setattr(statistical_friction, "texture_efficiency",
                        lambda plan: 0.)
    observed, changed = _rendered()
    np.testing.assert_array_equal(observed, baseline)
    assert normal["R_tex"] == changed["R_tex"]
    assert normal["expected_radiation_j"] > 0.
    assert changed["expected_radiation_j"] == 0.
