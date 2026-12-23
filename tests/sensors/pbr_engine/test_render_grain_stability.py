"""Grain energy, occupancy and causality."""

from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.signal import resample_poly

from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from physical_fixtures import renderer as renderer


def test_grain_response_yields_usable_modes():
    bean = resolve_si_material("bean_grain")
    steel = resolve_si_material("steel")
    _, _, f_small, rt_small = dc.grain_response(
        bean, steel, 0.003, 0.001, SR, 0.5, 0.8
    )
    assert len(f_small) == 1 or len(np.unique(np.round(f_small, 3))) > 1
    _, _, f_tiny, rt_tiny = dc.grain_response(
        bean, steel, 0.0002, 0.0001, SR, 0.5, 0.8
    )
    k_tiny = dc.modal_kernel(f_tiny, rt_tiny, np.ones(len(f_tiny)), SR)
    assert np.all(np.isfinite(k_tiny)) and float(
        np.linalg.norm(k_tiny)
    ) == pytest.approx(1.0)


def test_grain_impacts_respects_event_parameters():
    bean = resolve_si_material("bean_grain")
    steel = resolve_si_material("steel")
    g_imp = dc.grain_impacts(
        [DiscreteStrikeEvent(0.01, 0.001, 0.0)],
        4800,
        SR,
        bean,
        steel,
        0.2,
        0.002,
        0.8,
        GLOBAL_MIC_GAIN,
    )
    assert np.all(np.isfinite(g_imp)) and float(np.max(np.abs(g_imp))) > 0.0
    g_t1 = dc.grain_impacts(
        [DiscreteStrikeEvent(0.01, 0.001, 0.5, tau_c_s=0.0001)],
        4800,
        SR,
        bean,
        steel,
        0.2,
        0.002,
        0.8,
        GLOBAL_MIC_GAIN,
    )
    g_t2 = dc.grain_impacts(
        [DiscreteStrikeEvent(0.01, 0.001, 0.5, tau_c_s=0.0200)],
        4800,
        SR,
        bean,
        steel,
        0.2,
        0.002,
        0.8,
        GLOBAL_MIC_GAIN,
    )
    assert not np.allclose(g_t1, g_t2)


def test_grain_rate_above_nyquist_changes_the_bed():
    n = 4800
    o_r1 = CausalSceneObservation(
        "granular_flow",
        0.1,
        n,
        17,
        granular_submode="mineral_pour",
        primary_material="bean_grain",
        secondary_material="glass",
        power_w_48k=np.full(n, 0.002),
        grain_rate_hz_48k=np.full(n, 48000.0),
    )
    o_r2 = replace(o_r1, grain_rate_hz_48k=np.full(n, 1200000.0))
    b1, _, _ = dc.render_grains(o_r1, SR, GLOBAL_MIC_GAIN)
    b2, _, _ = dc.render_grains(o_r2, SR, GLOBAL_MIC_GAIN)
    assert not np.allclose(b1, b2)


def test_late_grain_impact_preserves_earlier_samples(renderer):
    # A 2 J impact at 150 ms cannot alter the first 5000 samples.
    o_g1 = CausalSceneObservation(
        "granular_flow",
        0.2,
        9600,
        3,
        granular_submode="shake_pour",
        primary_material="fine_grain",
        secondary_material="glass",
        events=[DiscreteStrikeEvent(0.005, 0.001, 0.4, event_role="grain")],
    )
    o_g2 = replace(
        o_g1,
        events=o_g1.events
        + [DiscreteStrikeEvent(0.15, 2.0, 2.0, event_role="grain")],
    )
    yg1, _ = renderer.render_stream_window(o_g1)
    yg2, _ = renderer.render_stream_window(o_g2)
    np.testing.assert_array_equal(yg1[:5000], yg2[:5000])


def test_hot_glass_grain_packet_is_linear_above_full_scale(renderer):
    obs_hot = CausalSceneObservation(
        "granular_flow",
        0.15,
        7200,
        5,
        granular_submode="shake_pour",
        primary_material="glass",
        secondary_material="hardwood",
        support_dims_m=(0.12, 0.108, 0.001),
        events=[DiscreteStrikeEvent(0.02, 0.2, 2.0, event_role="grain")],
    )
    y_hot, meta = renderer.render_stream_window(obs_hot)
    quiet = replace(obs_hot.events[0], energy_j=0.05)
    y_low, _ = renderer.render_stream_window(replace(obs_hot, events=[quiet]))
    peak = max(
        float(np.max(np.abs(y_hot))),
        float(np.max(np.abs(resample_poly(y_hot, 1, 2)))),
    )
    assert np.isfinite(y_hot).all()
    assert GLOBAL_MIC_GAIN * peak > 1.0
    np.testing.assert_allclose(y_hot, 2 * y_low, rtol=1.0e-6)
    radiated = 4 * math.pi * np.sum(y_hot.astype(float) ** 2)
    energy = radiated / (SR * AIR_IMPEDANCE)
    assert 0 < energy < obs_hot.events[0].energy_j
    assert meta["pressure_budget"]["source_reference_energy_j"] == (
        pytest.approx(energy)
    )


def test_grain_rng_prefix_ignores_suffix_occupancy():
    rate1 = np.full(480, 1.0e11)
    rate2 = rate1.copy()
    rate2[240:] = 48000.0
    o_hi1 = CausalSceneObservation(
        "granular_flow",
        0.01,
        480,
        3,
        granular_submode="mineral_pour",
        primary_material="bean_grain",
        secondary_material="glass",
        power_w_48k=np.full(480, 0.01),
        grain_rate_hz_48k=rate1,
    )
    o_hi2 = replace(o_hi1, grain_rate_hz_48k=rate2)
    b_hi1, _, _ = dc.render_grains(o_hi1, SR, GLOBAL_MIC_GAIN)
    b_hi2, _, _ = dc.render_grains(o_hi2, SR, GLOBAL_MIC_GAIN)
    np.testing.assert_array_equal(b_hi1[:240], b_hi2[:240])
