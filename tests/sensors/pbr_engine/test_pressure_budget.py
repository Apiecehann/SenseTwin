"""Contact credit diagnostics never limit linear PCM finalization."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    SR,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    FULL_FIELD_CREDIT_SCALE,
    FULL_FIELD_POWER_SCALE,
    PressureBudgetMixin,
)


def _observation(power=None, events=(), n_samples=4):
    return CausalSceneObservation(
        "group_impact", n_samples / SR, n_samples, 1,
        power_w_48k=(np.zeros(0) if power is None else power),
        events=list(events),
    )


def test_empty_power_is_zero_then_event_energy_is_added():
    event = DiscreteStrikeEvent(1 / SR, 0.01)
    credit = PressureBudgetMixin._contact_credit(_observation(events=[event]))
    expected = np.zeros(4)
    expected[1] = SR * event.energy_j * AIR_IMPEDANCE / (4 * math.pi)
    np.testing.assert_allclose(credit, expected, rtol=1.0e-15)


def test_simultaneous_event_energies_add_at_one_sample():
    events = [
        DiscreteStrikeEvent(1 / SR, 0.01),
        DiscreteStrikeEvent(1 / SR, 0.02),
        DiscreteStrikeEvent(3 / SR, 0.03),
    ]
    credit = PressureBudgetMixin._contact_credit(
        _observation(events=events))
    assert credit[0] == 0.0
    assert credit[1] == pytest.approx(SR * 0.03 * AIR_IMPEDANCE
                                      / (4 * math.pi))
    assert credit[2] == 0.0
    assert credit[3] == pytest.approx(SR * 0.03 * AIR_IMPEDANCE
                                      / (4 * math.pi))


def test_sample_aligned_power_is_clamped_without_mutating_input():
    power = np.array([-1.0, 0.5, 0.0, 2.0])
    original = power.copy()
    event = DiscreteStrikeEvent(2 / SR, 0.01)
    credit = PressureBudgetMixin._contact_credit(
        _observation(power=power, events=[event]))
    expected = np.array([0.0, 0.5, 0.0, 2.0])
    expected *= AIR_IMPEDANCE / (4 * math.pi)
    expected[2] += 0.01 * FULL_FIELD_CREDIT_SCALE
    np.testing.assert_allclose(credit, expected, rtol=1.0e-15)
    np.testing.assert_array_equal(power, original)


@pytest.mark.parametrize("shape", [(3,), (4, 1), (1, 4)])
def test_nonempty_power_must_be_sample_aligned(shape):
    with pytest.raises(ValueError, match="sample-aligned"):
        PressureBudgetMixin._contact_credit(
            _observation(power=np.zeros(shape)))


def test_credit_scales_separate_continuous_power_and_event_energy():
    scale = AIR_IMPEDANCE / (4 * math.pi)
    assert FULL_FIELD_POWER_SCALE == pytest.approx(scale, rel=1e-15)
    assert FULL_FIELD_CREDIT_SCALE == pytest.approx(scale * SR, rel=1e-15)


def test_continuous_credit_does_not_limit_or_scale_pressure():
    renderer = PressureBudgetMixin()
    n_samples = SR
    power = np.full(n_samples, 1.0e-7)
    obs = _observation(power=power, n_samples=n_samples)
    pressure = np.full(n_samples, 0.5 / GLOBAL_MIC_GAIN)
    original = pressure.copy()
    pcm, meta = renderer._finalize_pressure(pressure, obs)
    np.testing.assert_array_equal(
        pcm, np.full(n_samples, 0.5, dtype=np.float32))
    np.testing.assert_array_equal(pressure, original)
    budget = meta["pressure_budget"]
    assert budget["source_reference_energy_j"] > budget["credited_work_j"]
    assert not budget["clipped"]


def test_discrete_credit_does_not_limit_or_scale_pressure():
    renderer = PressureBudgetMixin()
    event = DiscreteStrikeEvent(0.0, 1.0e-7)
    obs = _observation(events=[event], n_samples=SR)
    pressure = np.zeros(SR)
    pressure[0] = 0.5 / GLOBAL_MIC_GAIN
    original = pressure.copy()
    pcm, meta = renderer._finalize_pressure(pressure, obs)
    budget = meta["pressure_budget"]
    np.testing.assert_array_equal(pressure, original)
    assert pcm[0] == np.float32(0.5)
    assert np.count_nonzero(pcm) == 1
    assert budget["source_reference_energy_j"] > budget["credited_work_j"]
    assert not budget["clipped"]
    assert pcm.dtype == np.float32


def test_finalizer_reports_independent_joules_from_final_pcm():
    renderer = PressureBudgetMixin()
    power = np.full(4, 1.0e-6)
    event = DiscreteStrikeEvent(2 / SR, 0.002)
    obs = _observation(power=power, events=[event])
    pcm, meta = renderer._finalize_pressure(np.full(4, 1.0e-3), obs)
    pressure = pcm.astype(float) / GLOBAL_MIC_GAIN
    expected = 4 * math.pi * np.sum(pressure ** 2) / (AIR_IMPEDANCE * SR)
    budget = meta["pressure_budget"]
    assert budget["source_reference_energy_j"] == pytest.approx(expected, rel=1e-15)
    assert budget["credited_work_j"] == pytest.approx(
        np.sum(power) / SR + event.energy_j, rel=1e-15)
    assert budget["source_reference_energy_j"] > 0.0
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))


def test_finalizer_is_prefix_exact():
    renderer = PressureBudgetMixin()
    event = DiscreteStrikeEvent(2 / SR, 0.002)
    obs = _observation(power=np.full(4, 1.0e-6), events=[event])
    pressure = np.array([1.0e-3, 2.0e-3, 3.0e-3, 4.0e-3])
    full, _ = renderer._finalize_pressure(pressure, obs)
    prefix_obs = _observation(
        power=obs.power_w_48k[:3], events=[event], n_samples=3)
    prefix, _ = renderer._finalize_pressure(pressure[:3], prefix_obs)
    np.testing.assert_array_equal(prefix, full[:3])


def test_zero_credit_pressure_scales_linearly_without_clipping():
    renderer = PressureBudgetMixin()
    pressure = np.array([1.0e-5, -2.0e-5, 3.0e-5, -4.0e-5])
    original = pressure.copy()
    obs = _observation()
    pcm, meta = renderer._finalize_pressure(pressure, obs)
    expected = (GLOBAL_MIC_GAIN * pressure).astype(np.float32)
    np.testing.assert_array_equal(pcm, expected)
    np.testing.assert_array_equal(pressure, original)
    assert meta["pressure_budget"]["credited_work_j"] == 0.0
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert 0.0 < float(np.max(np.abs(pcm))) < 1.0
    assert not meta["pressure_budget"]["clipped"]


def test_hundredth_joule_event_clips_final_peak_to_one():
    renderer = PressureBudgetMixin()
    event = DiscreteStrikeEvent(1 / SR, 1 / 100)
    obs = _observation(events=[event])
    pcm, meta = renderer._finalize_pressure(np.full(4, 1.0e3), obs)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert float(np.max(np.abs(pcm))) == 1.0
    assert meta["pressure_budget"]["clipped"]


def test_finalizer_rejects_float32_overflow():
    renderer = PressureBudgetMixin()
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="finite"):
        renderer._finalize_object_pressure(np.full(4, 1.0e300))
