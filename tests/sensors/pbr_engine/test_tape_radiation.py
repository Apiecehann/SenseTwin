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
from sensetwin.sensors.audio.pbr_engine.render.kernels import avalanche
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
    area, frequency = avalanche._sheet_radiation_scales(
        obs, material, .00008)
    efficiency = surface_radiation_efficiency(
        material, area, .00008, frequency)
    return area, frequency, efficiency


def _radiated_joules(pcm):
    pressure = pcm.astype(np.float64)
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


def test_unresolved_phase_preserves_incident_polarity_across_scales():
    power = np.zeros(4096)
    power[0] = .02
    obs = replace(_tape(power), seed=129)
    original, meta = grains.render_avalanche(obs, 48000., 1.)
    scale = 1 + 90.e-15
    louder = replace(obs, power_w_48k=power * scale)
    changed, _ = grains.render_avalanche(louder, 48000., 1.)
    assert meta["micro_snaps"] == 1
    assert np.any(original)
    np.testing.assert_allclose(
        changed, original.astype(float) * np.sqrt(scale), rtol=1.e-7, atol=0.)


def test_tape_snaps_receive_ninety_percent_of_continuous_work(monkeypatch):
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
    assert radiated == pytest.approx(.9 * efficiency * work_j, rel=.10)


def test_tape_fixed_seed_continuous_energy_stays_within_work_budget():
    obs = _tape(np.full(96000, .008))
    _, _, efficiency = _scales(obs)
    pcm, _ = grains.render_avalanche(obs, 48000., 1.0)
    work_j = float(np.sum(obs.power_w_48k)) / 48000.
    assert _radiated_joules(pcm) <= efficiency * work_j


def test_tape_continuous_work_split_matches_analytic_budget(monkeypatch):
    material = resolve_si_material("adhesive_tape")
    gauge = .080 / material.density_kg_m3
    obs = _tape(np.full(48000, .02), dims=(.20, .10, gauge))
    work_j = float(np.sum(obs.power_w_48k)) / 48000.
    mic_gain = 1.e-3

    def component_joules(component):
        calls = 0

        def fixed_rng(seed):
            nonlocal calls
            calls += 1
            if component == "snap" and calls % 4 == 0:
                return SimpleNamespace(standard_normal=lambda n: np.zeros(n))
            if component == "bed" and calls % 4 == 1:
                return SimpleNamespace(
                    poisson=lambda mean: np.zeros_like(mean, dtype=int))
            return SimpleNamespace(
                poisson=lambda mean: (
                    np.arange(len(mean)) % 100 == 0).astype(int),
                lognormal=lambda mean, sigma, size: np.ones(size),
                choice=lambda values, size: np.ones(size),
                standard_normal=lambda n: np.ones(n))

        monkeypatch.setattr(grains.np.random, "default_rng", fixed_rng)
        monkeypatch.setattr(avalanche, "band_pulse",
                            lambda band, sr: np.ones(1))
        monkeypatch.setattr(avalanche, "surface_radiation_efficiency",
                            lambda *args: 1.0)
        pcm, _ = grains.render_avalanche(obs, 48000., mic_gain)
        return _radiated_joules(pcm) / mic_gain ** 2

    snap_j = component_joules("snap")
    bed_j = component_joules("bed")
    # First onset has one sample. Each later mark releases (1 - exp(-1))
    # of held work. The final 99 samples have no onset.
    retained = 1.
    for _ in range(479):
        retained = retained / np.e + 100
    pending = retained / np.e + 99
    released = work_j * (1 - pending / obs.n_samples)
    assert snap_j == pytest.approx(.9 * released, rel=1.e-6)
    assert bed_j == pytest.approx(.316 ** 2 * work_j, rel=1.e-6)
    assert .9 + .316 ** 2 == pytest.approx(.999856)
    assert 1.0 - (.9 + .316 ** 2) == pytest.approx(.000144)
    assert .9 + .316 ** 2 <= 1.0


def test_tape_macro_and_micro_work_coexist_and_event_split_is_invariant():
    power = np.full(24000, .008)
    event = DiscreteStrikeEvent(.02, .00002)
    micro = _tape(power)
    macro = _tape(np.zeros_like(power), [event])
    both = _tape(power, [event])
    micro_pcm, _ = grains.render_avalanche(micro, 48000., 1.0)
    macro_pcm, _ = grains.render_avalanche(macro, 48000., 1.0)
    both_pcm, _ = grains.render_avalanche(both, 48000., 1.0)
    onset = round(event.time_s * 48000.)
    np.testing.assert_array_equal(both_pcm[:onset], micro_pcm[:onset])
    assert not np.any(macro_pcm[:onset])
    # The common delay line releases exactly the additional packet work.
    # Compare integrated energy after the response has left the line.
    extra = _radiated_joules(both_pcm) - _radiated_joules(micro_pcm)
    assert extra == pytest.approx(_radiated_joules(macro_pcm), rel=1.e-6)
    _, _, efficiency = _scales(both)
    work_j = float(np.sum(power)) / 48000. + event.energy_j
    assert _radiated_joules(both_pcm) <= efficiency * work_j
    split = replace(both, events=[DiscreteStrikeEvent(.02, .00001),
                                  DiscreteStrikeEvent(.02, .00001)])
    split_pcm, _ = grains.render_avalanche(split, 48000., 1.0)
    np.testing.assert_array_equal(both_pcm, split_pcm)
