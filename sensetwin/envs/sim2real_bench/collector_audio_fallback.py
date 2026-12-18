"""Analytic audio fallback used when WorldSonus dependencies are absent."""

from __future__ import annotations

import math

import numpy as np

from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    waveform_to_causal_logmel,
)


def analytic_audio(
    audio_meta,
    times: np.ndarray,
    forces: np.ndarray,
    speeds: np.ndarray,
    activities: np.ndarray,
    impulses: list[tuple[float, float, str]],
    duration_s: float,
    total_steps: int,
    seed: int,
) -> np.ndarray:
    """Returns lightweight causal fallback Log-Mel audio."""
    wave = analytic_waveform(
        audio_meta,
        times,
        forces,
        speeds,
        activities,
        impulses,
        duration_s,
        seed,
    )
    return waveform_to_causal_logmel(
        wave.astype(np.float32),
        total_steps,
        sr=48000,
    )


def analytic_waveform(
    audio_meta,
    times: np.ndarray,
    forces: np.ndarray,
    speeds: np.ndarray,
    activities: np.ndarray,
    impulses: list[tuple[float, float, str]],
    duration_s: float,
    seed: int,
) -> np.ndarray:
    """Returns fallback audio; speeds is kept for API compatibility only."""
    sr = 48000
    count = max(4800, int(round(duration_s * sr)))
    sample_times = np.arange(count, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    force = _interpolate(times, forces, sample_times)
    activity = _interpolate(times, activities, sample_times)
    envelope = (
        np.clip(force / 3.0, 0.0, 1.5)
        * np.clip(activity, 0.0, 1.0)
    )
    wave = rng.standard_normal(count) * 0.03 * envelope
    base = 780.0 / max(
        0.25,
        float(getattr(audio_meta, "mass_kg", 0.15)) ** 0.33,
    )
    decay = 18.0 * float(
        getattr(audio_meta, "damping_scale", 1.0)
    )
    for start_s, energy, _ in impulses:
        _add_impulse(wave, start_s, energy, base, decay, sr)
    return wave


def _add_impulse(
    wave: np.ndarray,
    start_s: float,
    energy: float,
    base: float,
    decay: float,
    sr: int,
) -> None:
    start = int(round(float(start_s) * sr))
    if not 0 <= start < wave.size or energy <= 0.0:
        return
    length = min(int(0.18 * sr), wave.size - start)
    elapsed = np.arange(length, dtype=np.float64) / float(sr)
    amplitude = min(0.65, math.sqrt(float(energy)) * 1.8)
    wave[start : start + length] += (
        amplitude
        * np.exp(-decay * elapsed)
        * (
            0.65 * np.sin(2.0 * math.pi * base * elapsed)
            + 0.35 * np.sin(2.0 * math.pi * 2.41 * base * elapsed)
        )
    )


def _interpolate(
    times: np.ndarray,
    values: np.ndarray,
    sample_times: np.ndarray,
) -> np.ndarray:
    if len(times) == 0:
        return np.zeros_like(sample_times)
    return np.interp(sample_times, times, values)
