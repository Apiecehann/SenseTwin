"""Analytic audio fallback used when WorldSonus dependencies are absent."""

from __future__ import annotations

import math
import re

import numpy as np

from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    waveform_to_causal_logmel,
)

_PLUCK_HZ_RE = re.compile(r"pluck_([0-9]+(?:\.[0-9]+)?)Hz", re.IGNORECASE)


def parse_pluck_f0_hz(label: str) -> float | None:
    """Extracts the measured fundamental frequency `f0` in Hz from event labels like `'pluck_440.000Hz'`."""
    m = _PLUCK_HZ_RE.search(str(label or ""))
    if m is None:
        return None
    f0 = float(m.group(1))
    return f0 if (20.0 <= f0 <= 12000.0 and math.isfinite(f0)) else None


def overlay_pitched_plucks(
    wave: np.ndarray,
    impulses: list[tuple[float, float, str]],
    *,
    sr: int = 48000,
) -> bool:
    """Synthesizes strictly causal damped nylon-string harmonic series for any `'pluck_<f0>Hz'` impulse events."""
    any_pitched = False
    for start_s, energy, label in impulses:
        f0 = parse_pluck_f0_hz(label)
        if f0 is None or energy <= 0.0:
            continue
        start = int(math.ceil(float(start_s) * sr))
        if not 0 <= start < wave.size:
            continue
        length = min(int(0.45 * sr), wave.size - start)
        elapsed = np.arange(length, dtype=np.float64) / float(sr)
        amplitude = min(0.75, max(0.18, math.sqrt(float(energy)) * 2.4))
        harmonic_sum = (
            0.55 * np.sin(2.0 * math.pi * f0 * elapsed)
            + 0.24 * np.sin(2.0 * math.pi * (2.0 * f0) * elapsed)
            + 0.12 * np.sin(2.0 * math.pi * (3.0 * f0) * elapsed)
            + 0.06 * np.sin(2.0 * math.pi * (4.0 * f0) * elapsed)
            + 0.03 * np.sin(2.0 * math.pi * (5.0 * f0) * elapsed)
        )
        wave[start : start + length] += amplitude * np.exp(-5.5 * elapsed) * harmonic_sum
        any_pitched = True
    return any_pitched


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
    """Synthesizes a lightweight strictly causal fallback waveform preserving pitched string plucks."""
    sr = 48000
    count = max(4800, int(round(duration_s * sr)), int(total_steps) * 1600)
    sample_times = np.arange(count, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    force = _interpolate(times, forces, sample_times)
    speed = _interpolate(times, speeds, sample_times)
    activity = _interpolate(times, activities, sample_times)
    envelope = (
        np.clip(force / 25.0, 0.0, 1.5)
        * np.clip(speed / 0.2, 0.05, 1.5)
        * (activity > 0.02)
    )
    wave = rng.standard_normal(count) * 0.03 * envelope
    base = 780.0 / max(
        0.25,
        float(getattr(audio_meta, "mass_kg", 0.15)) ** 0.33,
    )
    decay = 18.0 * float(
        getattr(audio_meta, "damping_scale", 1.0)
    )
    for start_s, energy, label in impulses:
        if parse_pluck_f0_hz(label) is not None:
            continue  # Handled with exact fundamental & harmonics by overlay_pitched_plucks below
        _add_impulse(wave, start_s, energy, base, decay, sr)
    overlay_pitched_plucks(wave, impulses, sr=sr)
    return waveform_to_causal_logmel(
        wave.astype(np.float32),
        total_steps,
        sr=sr,
    )


def _add_impulse(
    wave: np.ndarray,
    start_s: float,
    energy: float,
    base: float,
    decay: float,
    sr: int,
) -> None:
    # Causal ceiling quantization prevents sub-sample events from leaking backward before start_s.
    start = int(math.ceil(float(start_s) * sr))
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
    """Strictly causal zero-order hold: sample at ``t`` only reads driver measurements at ``<= t``."""
    t_arr = np.asarray(times, dtype=np.float64).reshape(-1)
    v_arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if t_arr.size == 0:
        return np.zeros_like(sample_times, dtype=np.float64)
    if t_arr.size != v_arr.size:
        raise ValueError(f"Driver time/value length mismatch: {t_arr.size} vs {v_arr.size}")
    if not np.isfinite(t_arr).all() or np.any(np.diff(t_arr) < 0.0):
        raise ValueError("Driver timestamps must be finite and monotonically non-decreasing")
    out = np.zeros_like(sample_times, dtype=np.float64)
    idx = np.searchsorted(t_arr, sample_times, side="right") - 1
    valid = idx >= 0
    out[valid] = v_arr[idx[valid]]
    return out
