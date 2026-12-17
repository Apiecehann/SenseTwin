"""Dimensional tape radiation scales and independent joule accounting."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.kernels import grains
from sensetwin.sensors.audio.pbr_engine.render.kernels.deform import (
    surface_radiation_efficiency,
)


def _tape(power, events=(), dims=(.20, .10, .00008)):
    n = len(power)
    return CausalSceneObservation(
        "soft_deform_fracture", n / 48000., n, 17,
        soft_submode="adhesive_peel", primary_material="adhesive_tape",
        power_w_48k=power, events=list(events), specimen_dims_m=dims)


def _scales(obs):
    material = resolve_si_material("adhesive_tape")
    area, frequency = grains._sheet_radiation_scales(
        obs, material, .00008)
    efficiency = surface_radiation_efficiency(
        material, area, .00008, frequency)
    return area, frequency, efficiency


def _radiated_joules(pcm):
    pressure = pcm.astype(np.float64) / GLOBAL_MIC_GAIN
    return 4.0 * np.pi * np.sum(pressure ** 2) / (AIR_IMPEDANCE * 48000.)


def test_tape_radiation_scales_are_finite_positive_sheet_quantities():
    obs = _tape(np.zeros(4800))
    area, frequency, efficiency = _scales(obs)
    assert area == pytest.approx(.20 * .10)
    assert np.isfinite(frequency) and frequency > 0.0
    assert 0.0 < efficiency < 1.0


def test_tape_area_lowers_frequency_and_raises_efficiency():
    small = _tape(np.zeros(4800), dims=(.10, .10, .00008))
    large = _tape(np.zeros(4800), dims=(.20, .10, .00008))
    small_area, small_hz, small_eta = _scales(small)
    large_area, large_hz, large_eta = _scales(large)
    assert large_area == pytest.approx(2.0 * small_area)
    assert 0.0 < large_hz < small_hz
    assert 0.0 < small_eta < large_eta < 1.0


def test_tape_without_authored_sheet_area_uses_safe_zero_efficiency():
    obs = _tape(np.zeros(4800), dims=None)
    assert _scales(obs) == (0.0, 0.0, 0.0)


def test_tape_area_accepts_authored_deforming_surface_geometry():
    obs = _tape(np.zeros(4800), dims=None)
    obs.scene_bodies = {"deforming_surface": {
        "dims_m": (.20, .10, .00008)}}
    area, frequency, efficiency = _scales(obs)
    assert area == pytest.approx(.20 * .10)
    assert np.isfinite(frequency) and frequency > 0.0
    assert 0.0 < efficiency < 1.0


def test_tape_macro_events_conserve_joules_and_split_invariant():
    events = [DiscreteStrikeEvent(.02, .00002),
              DiscreteStrikeEvent(.04, .00003)]
    obs = _tape(np.zeros(24000), events)
    pcm, _ = grains.render_avalanche(obs, 48000., 1.0)
    _, _, efficiency = _scales(obs)
    expected = efficiency * sum(event.energy_j for event in events)
    assert _radiated_joules(pcm) == pytest.approx(expected, rel=1.e-5)
    split = replace(obs, events=[DiscreteStrikeEvent(.02, .00001),
                                 DiscreteStrikeEvent(.02, .00001),
                                 events[1]])
    split_pcm, _ = grains.render_avalanche(split, 48000., 1.0)
    np.testing.assert_array_equal(pcm, split_pcm)


def test_tape_micro_snaps_conserve_continuous_work_within_sampling(monkeypatch):
    obs = _tape(np.full(96000, .008))
    _, _, efficiency = _scales(obs)
    original_rng = np.random.default_rng
    calls = 0

    def without_bed(seed):
        nonlocal calls
        calls += 1
        if calls % 4 == 0:
            return SimpleNamespace(standard_normal=lambda n: np.zeros(n))
        return original_rng(seed)

    monkeypatch.setattr(grains.np.random, "default_rng", without_bed)
    pcm, meta = grains.render_avalanche(obs, 48000., 1.0)
    work_j = float(np.sum(obs.power_w_48k)) / 48000.
    radiated = _radiated_joules(pcm)
    assert meta["micro_snaps"] > 700
    assert radiated == pytest.approx(efficiency * work_j, rel=.10)
    assert radiated <= 1.10 * efficiency * work_j
