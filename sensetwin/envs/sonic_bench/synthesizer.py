"""Causal 48 kHz physics-driven acoustic synthesizer & 64-bin Log-Mel extractor for SenseTwin-SonicBench."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import wave
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

from sensetwin.envs.sonic_bench.catalog import load_sonic_driver

# Base modal frequencies (Hz) & Q-factors per P1-P7 physical regime
_REGIME_MODES: dict[str, tuple[tuple[float, float, float], ...]] = {
    # (freq_hz, rel_gain, base_decay_1_s)
    "impact": ((420.0, 1.0, 26.0), (985.0, 0.62, 38.0), (2140.0, 0.35, 55.0), (3890.0, 0.18, 80.0)),
    "slide_roll": ((310.0, 0.8, 34.0), (790.0, 0.65, 48.0), (1850.0, 0.42, 65.0)),
    "mechanism": ((680.0, 0.9, 45.0), (1620.0, 0.85, 62.0), (3450.0, 0.60, 95.0), (6100.0, 0.35, 130.0)),
    "cloth_elastomer": ((240.0, 0.75, 42.0), (620.0, 0.55, 65.0), (1950.0, 0.40, 90.0)),
    "fracture_peel": ((540.0, 0.70, 50.0), (1780.0, 0.85, 78.0), (4200.0, 0.72, 115.0), (7400.0, 0.45, 150.0)),
    "fluid_cavity": ((360.0, 1.0, 18.0), (740.0, 0.72, 24.0), (1480.0, 0.45, 34.0)),
    "granular": ((820.0, 0.80, 68.0), (2350.0, 0.90, 95.0), (5100.0, 0.65, 135.0)),
}


def _seed_for(scene_id: str, variant: str) -> int:
    h = hashlib.sha256(f"{scene_id}:{variant}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def compute_log_mel_64(
    wav: np.ndarray,
    sr: int = 48000,
    n_fft: int = 2048,
    hop: int = 480,
    n_mels: int = 64,
    fmin: float = 55.0,
    fmax: float = 16000.0,
) -> np.ndarray:
    """Compute `(64, T_frames)` Log-Mel spectrogram in dB."""
    x = np.asarray(wav, dtype=np.float32)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(x) - n_fft) // hop
    strides = (x.strides[0] * hop, x.strides[0])
    framed = np.lib.stride_tricks.as_strided(x, shape=(n_frames, n_fft), strides=strides)
    spec = np.abs(np.fft.rfft(framed * win[None, :], axis=-1)) ** 2

    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr * 0.5, n_freqs)
    mel_pts = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz_pts = mel2hz(mel_pts)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - fl) / max(fc - fl, 1e-6)
        dn = (fr - fft_freqs) / max(fr - fc, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    mel_e = fb @ spec.T
    return (10.0 * np.log10(np.maximum(mel_e, 1e-10))).astype(np.float32)


def synthesize_sonic_variant(
    scene_id: str,
    variant: str = "A",
    *,
    sr: int = 48000,
) -> dict[str, Any]:
    """Synthesize causal 48 kHz contact audio directly from verified SenseTwin-SonicBench physical driver."""
    drv = load_sonic_driver(scene_id, variant)
    sc = drv["scene"]
    times = drv["times"]
    energy = np.maximum(0.0, drv["event_energy_j"])
    power = np.maximum(0.0, drv["power_w"])
    bright = np.clip(drv["brightness"], 0.05, 1.0)
    tau_s = max(2e-5, float(drv["contact_tau_s"]))
    dur_s = max(0.5, float(drv["duration_s"]))

    n_samples = int(round(dur_s * sr))
    wav = np.zeros(n_samples, dtype=np.float64)
    rng = np.random.default_rng(_seed_for(sc.scene_id, variant))

    # Deterministic per-scene structural pitch offset (+/- 18%) + contact_tau_s damping factor
    scene_hash = (_seed_for(sc.scene_id, "base") % 1000) / 1000.0
    pitch_scale = 0.84 + 0.34 * scene_hash
    # Longer contact duration tau_s (softer/damped contact) increases modal damping & lowers HF brightness!
    tau_ratio = np.clip(tau_s / 1.0e-4, 0.4, 8.0)
    damping_mult = float(tau_ratio ** 0.55)
    hf_roll = float(1.0 / (tau_ratio ** 0.35))

    modes = _REGIME_MODES.get(sc.mechanism, _REGIME_MODES["impact"])

    # 1. Discrete physical impact / snap / bubble / grain impulse excitations
    ev_idx = np.flatnonzero(energy > 1e-9)
    for idx in ev_idx:
        t_ev = float(times[idx])
        e_j = float(energy[idx])
        b_ev = float(bright[idx]) if idx < len(bright) else 0.5
        s0 = int(round(t_ev * sr))
        if s0 < 0 or s0 >= n_samples:
            continue
        ring_len = min(int(0.32 * sr), n_samples - s0)
        dt = np.arange(ring_len, dtype=np.float64) / float(sr)
        # Rising cavity pitch modulation for fluid_cavity regime
        cav_mult = (1.0 + 0.45 * (t_ev / dur_s)) if sc.mechanism == "fluid_cavity" else 1.0
        amp = min(0.85, math.sqrt(e_j) * 14.0 + 0.04 * (e_j ** 0.30))
        sig = np.zeros(ring_len, dtype=np.float64)
        for m_idx, (f_hz, g_m, dec_m) in enumerate(modes):
            freq = f_hz * pitch_scale * cav_mult * (0.92 + 0.22 * b_ev)
            if freq >= 0.46 * sr:
                continue
            hg = g_m * ((hf_roll * (0.65 + 0.7 * b_ev)) ** (0.5 * m_idx))
            dec = dec_m * damping_mult
            phase = rng.uniform(0.0, 2.0 * math.pi)
            sig += hg * np.exp(-dec * dt) * np.sin(2.0 * math.pi * freq * dt + phase)
        # Crisp broadband transient click at t=0..3ms
        click_n = min(int(0.003 * sr), ring_len)
        if click_n > 4:
            sig[:click_n] += 0.35 * hf_roll * rng.standard_normal(click_n) * np.hanning(click_n * 2)[click_n:]
        wav[s0 : s0 + ring_len] += amp * sig

    # 2. Continuous frictional / fluid / cloth / granular power_w texture stream
    if len(times) >= 2 and np.any(power > 1e-9):
        t_audio = np.arange(n_samples, dtype=np.float64) / float(sr)
        p_t = np.interp(t_audio, times, power, left=0.0, right=0.0)
        b_t = np.interp(t_audio, times, bright, left=0.5, right=0.5)
        env_c = np.sqrt(np.maximum(p_t, 0.0)) * 2.4
        env_c = np.minimum(env_c, 0.55)
        mean_b = float(np.mean(b_t[p_t > 1e-9])) if np.any(p_t > 1e-9) else 0.5
        lo_hz = max(90.0, 220.0 * pitch_scale)
        hi_hz = min(sr * 0.44, (2400.0 + 6800.0 * mean_b * hf_roll) * pitch_scale)
        if hi_hz > lo_hz + 120.0:
            sos = butter(3, [lo_hz / (0.5 * sr), hi_hz / (0.5 * sr)], btype="bandpass", output="sos")
            noise = sosfilt(sos, rng.standard_normal(n_samples))
        else:
            noise = rng.standard_normal(n_samples) * 0.25
        wav += env_c * noise * 0.42

    # Soft limiter preserving dynamic range differences across A/B/C/D variants!
    wav_f32 = np.tanh(wav * 0.9).astype(np.float32)
    log_mel = compute_log_mel_64(wav_f32, sr=sr)
    return {
        "scene_id": sc.scene_id,
        "variant": variant.upper(),
        "sr": sr,
        "duration_s": dur_s,
        "waveform": wav_f32,
        "log_mel_64": log_mel,
        "driver": drv,
    }


def save_wav_pcm16(path: str | Path, wav: np.ndarray, sr: int = 48000) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(np.asarray(wav, dtype=np.float64) * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return p
