"""Causal Bench features with one trailing spectrum every 200 samples."""

from __future__ import annotations

import numpy as np
import scipy.signal


def _build_mel_filterbank(
    sr: int = 48000,
    n_fft: int = 1024,
    n_mels: int = 64,
    fmin: float = 60.0,
    fmax: float = 20000.0,
) -> np.ndarray:
    def hz_to_mel(freq: float) -> float:
        return 2595.0 * np.log10(1.0 + freq / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(
        hz_to_mel(fmin),
        hz_to_mel(fmax),
        n_mels + 2,
    )
    bins = np.floor(
        (n_fft + 1) * mel_to_hz(mels) / sr
    ).astype(int)
    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for index in range(1, n_mels + 1):
        left, center, right = bins[index - 1 : index + 2]
        center = max(center, left + 1)
        right = max(right, center + 1)
        _fill_mel_triangle(
            bank[index - 1],
            left,
            center,
            right,
        )
    return bank


def _fill_mel_triangle(
    row: np.ndarray,
    left: int,
    center: int,
    right: int,
) -> None:
    for column in range(left, min(center, row.size)):
        row[column] = (column - left) / float(center - left)
    for column in range(center, min(right, row.size)):
        row[column] = (right - column) / float(right - center)


_MEL_FB = _build_mel_filterbank()


def waveform_to_causal_logmel(
    wave_48k: np.ndarray,
    total_steps: int,
    sr: int = 48000,
) -> np.ndarray:
    """Converts a waveform to causal ``(steps, mels, frames, 1)`` frames."""
    _, _, spectrum = scipy.signal.stft(
        np.pad(wave_48k, (1024 - 200, 0)),
        fs=sr,
        nperseg=1024,
        noverlap=1024 - 200,
        boundary=None,
    )
    mel = np.log10(_MEL_FB @ (np.abs(spectrum) ** 2) + 1e-8)
    output = np.full(
        (total_steps, 64, 16, 1),
        -8.0,
        dtype=np.float32,
    )
    for step in range(total_steps):
        output[step, :, :, 0] = _mel_window(mel, step)
    return output


def _mel_window(mel: np.ndarray, step: int) -> np.ndarray:
    end = min(mel.shape[1], (step + 1) * 8)
    start = end - 16
    if start >= 0:
        return mel[:, start:end]
    window = np.full((mel.shape[0], 16), -8.0, dtype=np.float32)
    if end > 0:
        window[:, -end:] = mel[:, :end]
    return window
