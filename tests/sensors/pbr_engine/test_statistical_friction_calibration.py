"""Calibration, source-energy and retarded dual-microphone regressions."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_friction_metrics import (
    activity_metrics,
)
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
from test_statistical_friction import OBJECTS, _chunk, _row


def _listener(position):
    return SimpleNamespace(receiver_at=lambda t: np.asarray(position))


def _rendered(power=1.0, load=1.0):
    chunk = _chunk((_row(power=power, load=load),))
    pcm = np.zeros((24000, 1))
    renderer = StatisticalFrictionRenderer(
        OBJECTS, listeners=(_listener((0.0, 0.0, 1.02)),)
    )
    renderer.render_chunk(chunk, pcm)
    audio = GLOBAL_MIC_GAIN * pcm[:, 0]
    return audio, renderer.meta["energy"]["pair_energy"][0]


def test_surface_gain_is_calibrated_without_power_inflation():
    baseline, row = _rendered()
    stronger, strong_row = _rendered(power=4.0)
    delay = round(48000.0 / C_AIR)
    body = baseline[delay + 1:]
    plan = _compiled_plan(load=1.0, contact_mu=0.01)
    expected = (GLOBAL_MIC_GAIN * row["pressure_per_sqrt_w"]
                * (1.0 + plan.grain_depth))
    # The unipolar envelope is bounded by its measured grain depth.
    assert 0.0 < np.sqrt(np.mean(body ** 2)) < expected
    assert np.max(np.abs(body)) <= expected * (1.0 + 1.e-12)
    np.testing.assert_allclose(stronger, 2.0 * baseline, rtol=1.e-12)
    centered = body - np.mean(body)
    crest = np.max(np.abs(centered)) / np.sqrt(np.mean(centered ** 2))
    # Identity shaping keeps crest contrast without squared zero valleys.
    assert 2.5 < crest < 10.0
    assert row["pressure_per_sqrt_w"] == pytest.approx(
        energy.texture_pressure_per_sqrt_w(
            _compiled_plan(load=1.0, contact_mu=0.01)))
    assert row["eta"] == pytest.approx(
        4.0 * np.pi * row["pressure_per_sqrt_w"] ** 2 / AIR_IMPEDANCE)
    assert row["pressure_provenance"] == "CompiledSlidePlan.texture_branch"
    assert row["contact_mu"] == pytest.approx(0.01)
    assert row["reference_load_n"] == pytest.approx(1.0)
    assert row["normal_pressure_per_sqrt_w"] == 0.0
    assert strong_row["eta"] == pytest.approx(row["eta"])


def _compiled_plan(load, contact_mu):
    from sensetwin.sensors.audio.pbr_engine.core.friction_stream import (
        aggregate_pair,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.slide.plan import (
        compile_two_body_slide_plan,
    )
    from sensetwin.sensors.audio.pbr_engine.render import (
        statistical_friction_geometry as geometry,
    )
    row = _row(load=load, force=contact_mu * load)
    evidence = aggregate_pair(_chunk((row,)))
    geom_a, geom_b = geometry.geometry_dicts(OBJECTS, evidence)
    return compile_two_body_slide_plan(
        geom_a.material_prior, geom_b.material_prior, geom_a, geom_b,
        contact_mu, preload_n=load)


def test_plan_material_geometry_and_load_set_texture_pressure():
    _, light = _rendered(load=1.0)
    _, heavy = _rendered(load=8.0)
    assert light["pressure_per_sqrt_w"] != heavy["pressure_per_sqrt_w"]
    assert heavy["reference_load_n"] == pytest.approx(8.0)
    assert heavy["pressure_per_sqrt_w"] == pytest.approx(
        energy.texture_pressure_per_sqrt_w(
            _compiled_plan(load=8.0, contact_mu=0.01)))


def test_chunk_source_energy_survives_flat_telemetry_serialization():
    from scripts.benchmark_sonic_collide_events import audit_events

    chunk = _chunk((_row(power=1.e-4),))
    expected = 1.e-4 * 0.5
    assert chunk.energy_j == pytest.approx(expected)
    record = {"kind": "event", "name": "automatic_contact.friction_chunk",
              **asdict(chunk)}
    events = audit_events((record,), 1.0, set())
    assert events["source_energy_j"] == pytest.approx(expected)
    assert events["errors"] == []


def test_activity_allowance_funds_captured_work():
    rows = (_row(power=1.e-4), _row(start=0.5, end=0.6, power=0.0,
                                    force=0.0))
    metrics = activity_metrics(rows)
    assert 0.0 < metrics["captured_work_j"] <= metrics["allowance_work_j"]
    assert metrics["allowance_work_j"] == pytest.approx(1.e-4 * 0.5)


def test_radiated_pcm_energy_averages_identical_microphone_channels():
    samples = np.array((1.0, -2.0, 3.0, -4.0))
    sample_rate = 48000
    expected = (4.0 * np.pi / (AIR_IMPEDANCE * sample_rate)
                * np.sum(samples ** 2))
    mono = energy.radiated_pcm_energy(samples, sample_rate)
    single_channel = energy.radiated_pcm_energy(
        samples[:, None], sample_rate)
    dual_channel = energy.radiated_pcm_energy(
        np.column_stack((samples, samples)), sample_rate)
    assert mono == pytest.approx(expected)
    assert single_channel == pytest.approx(expected)
    assert dual_channel == pytest.approx(expected)


def test_ledger_radiated_loss_and_unradiated_close_allowance():
    chunk = _chunk((_row(power=1.e-4),))
    renderer = StatisticalFrictionRenderer(OBJECTS)
    pcm = np.zeros((24000, 1))
    renderer.render_chunk(chunk, pcm)
    row = renderer.meta["energy"]["pair_energy"][0]
    total = sum(row[name] for name in (
        "R_tex", "R_mod", "L_mod", "V_mod", "W_unradiated"))
    assert row["R_tex"] == pytest.approx(
        energy.radiated_pcm_energy(pcm, 48000))
    assert row["R_tex"] <= row["A_tex"]
    assert row["A_tex"] == pytest.approx(row["eta"] * row["W_allowance"])
    assert row["W_captured"] == pytest.approx(1.e-4 * 0.5)
    assert row["W_allowance"] == pytest.approx(1.e-4 * 0.5)
    assert total == pytest.approx(row["W_allowance"])
    residual = row["W_allowance"] - total
    assert residual == pytest.approx(0.0, abs=1.e-15)


def test_physical_texture_is_capped_to_plan_acoustic_allowance(monkeypatch):
    renderer = StatisticalFrictionRenderer(OBJECTS)
    monkeypatch.setattr(renderer, "_texture", lambda chunk, plan: np.full(
        24000, 1000.0))
    pcm = np.zeros((24000, 1))
    renderer.render_chunk(_chunk((_row(power=1.e-4),)), pcm)
    row = renderer.meta["energy"]["pair_energy"][0]
    assert row["energy_scale_caps"] == 1
    assert row["R_tex"] == pytest.approx(row["A_tex"])
    assert row["R_tex"] == pytest.approx(
        energy.radiated_pcm_energy(pcm, 48000))
    assert row["W_captured"] == pytest.approx(1.e-4 * 0.5)
    assert row["W_allowance"] == pytest.approx(1.e-4 * 0.5)


def test_microphone_distance_sets_retarded_delay_and_inverse_amplitude():
    sr = 48000
    waveform = np.arange(12000, dtype=float) / 12000.0
    near = texture_module.microphone_phase(
        waveform, 0, (0.0, 0.0, 0.0), _listener((1.0, 0.0, 0.0)), sr)
    far = texture_module.microphone_phase(
        waveform, 0, (0.0, 0.0, 0.0), _listener((2.0, 0.0, 0.0)), sr)
    near_delay = sr / C_AIR
    far_delay = 2.0 * sr / C_AIR
    indices = np.arange(len(waveform))
    expected_near = np.interp(indices - near_delay, indices, waveform)
    expected_far = np.interp(indices - far_delay, indices, waveform) / 2.0
    np.testing.assert_allclose(near[200:], expected_near[200:], atol=1.e-12)
    np.testing.assert_allclose(far[200:], expected_far[200:], atol=1.e-12)
    assert not np.array_equal(near, far)


def test_retarded_phase_uses_absolute_listener_time_for_late_windows():
    sr = 48000
    origin = 12 * sr
    observed = []

    def receiver_at(times):
        observed.append(np.asarray(times).copy())
        return np.ones(np.asarray(times).shape + (3,))

    listener = SimpleNamespace(receiver_at=receiver_at)
    samples = np.ones(4096)
    texture_module.microphone_phase(
        samples, 0, (0.0, 0.0, 0.0), listener, sr, origin_sample=origin)
    retarded = (origin - 1.0) / sr
    assert any(np.any(np.abs(times - retarded) < 2.0 / sr)
               for times in observed)
    assert all(np.min(times) > 11.0 for times in observed)
