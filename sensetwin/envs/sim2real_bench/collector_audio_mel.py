"""Causal waveform conversion and streaming Mel ring shared by Bench audio synthesizers & Twin26 evaluators."""

from __future__ import annotations

import numpy as np
import scipy.signal

STFT_SR: int = 48000
STFT_N_FFT: int = 1024
STFT_HOP: int = 200
STFT_LEFT_PAD: int = STFT_N_FFT - STFT_HOP  # 824 historical samples -> zero future leakage
MEL_BINS: int = 64
MEL_WINDOW_COLS: int = 16
MEL_STEP_COLS: int = 8  # 8 * 200 = 1600 samples = 1/30 s @ 48 kHz
MEL_SILENCE_LOG10: float = -8.0


def _build_mel_filterbank(
    sr: int = STFT_SR,
    n_fft: int = STFT_N_FFT,
    n_mels: int = MEL_BINS,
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


def _causal_stft_logmel_columns(
    padded_wave: np.ndarray,
    *,
    sr: int = STFT_SR,
) -> np.ndarray:
    """Computes log10-Mel columns from an explicitly left-padded waveform with zero implicit boundary padding."""
    fb = _MEL_FB if sr == STFT_SR else _build_mel_filterbank(sr=sr)
    if padded_wave.size < STFT_N_FFT:
        return np.empty((MEL_BINS, 0), dtype=np.float32)
    _, _, spectrum = scipy.signal.stft(
        padded_wave,
        fs=sr,
        nperseg=STFT_N_FFT,
        noverlap=STFT_LEFT_PAD,
        boundary=None,
        padded=False,
    )
    power = np.abs(spectrum) ** 2
    return np.log10(fb @ power + 1e-8).astype(np.float32)


def waveform_to_causal_logmel(
    wave_48k: np.ndarray,
    total_steps: int,
    sr: int = STFT_SR,
    *,
    strict_length: bool = False,
) -> np.ndarray:
    """Converts a waveform to strictly causal ``(steps, 64, 16, 1)`` Log-Mel frames.

    Frame ``f`` covers original samples ``[f * 200 - 824, (f + 1) * 200)``, so step ``k``
    (using columns ``f <= 8 * k + 7``) reads at most sample ``1600 * (k + 1) - 1`` and has
    exact ``0.0`` sensitivity to any future impulse at ``>= 1600 * (k + 1)``.
    """
    if total_steps < 0:
        raise ValueError(f"total_steps must be non-negative; got {total_steps}")
    if int(sr) != STFT_SR:
        raise ValueError(
            f"Twin26 causal 824-left-pad STFT requires sr={STFT_SR} Hz (1600 samples = 8x200 hop); got sr={sr}"
        )
    if total_steps == 0:
        return np.empty((0, MEL_BINS, MEL_WINDOW_COLS, 1), dtype=np.float32)

    wave = np.asarray(wave_48k, dtype=np.float32).reshape(-1)
    samples_per_step = int(round(sr / 30.0))
    required_samples = total_steps * samples_per_step
    if strict_length and wave.size < required_samples:
        raise ValueError(
            f"Causal audio waveform has {wave.size} samples (< required {required_samples} for {total_steps} steps @ {sr} Hz)"
        )
    if wave.size < required_samples:
        wave = np.pad(wave, (0, required_samples - wave.size), mode="constant")

    padded = np.pad(wave, (STFT_LEFT_PAD, 0), mode="constant")
    mel = _causal_stft_logmel_columns(padded, sr=sr)
    output = np.full(
        (total_steps, MEL_BINS, MEL_WINDOW_COLS, 1),
        MEL_SILENCE_LOG10,
        dtype=np.float32,
    )
    for step in range(total_steps):
        output[step, :, :, 0] = _mel_window(mel, step)
    return output


def _mel_window(mel: np.ndarray, step: int) -> np.ndarray:
    end = min(mel.shape[1], (step + 1) * MEL_STEP_COLS)
    start = end - MEL_WINDOW_COLS
    if start >= 0:
        return mel[:, start:end]
    window = np.full((mel.shape[0], MEL_WINDOW_COLS), MEL_SILENCE_LOG10, dtype=np.float32)
    if end > 0:
        window[:, -end:] = mel[:, :end]
    return window


class CausalMelStream:
    """Online 30 Hz streaming causal Log-Mel ring matching ``waveform_to_causal_logmel`` within ``1e-6``.

    Maintains the ``824``-sample STFT history tail and a ``(64, 16)`` sliding Mel buffer initialized to ``-8.0``,
    advancing ``8`` Mel columns per ``1600``-sample (33.33 ms @ 48 kHz) control step.
    """

    def __init__(self, sr: int = STFT_SR) -> None:
        if int(sr) != STFT_SR:
            raise ValueError(f"CausalMelStream requires sr={STFT_SR} Hz; got sr={sr}")
        self.sr = int(sr)
        self.samples_per_step = int(round(self.sr / 30.0))
        self._tail = np.zeros((STFT_LEFT_PAD,), dtype=np.float32)
        self._ring = np.full((MEL_BINS, MEL_WINDOW_COLS), MEL_SILENCE_LOG10, dtype=np.float32)

    def reset(self) -> None:
        self._tail.fill(0.0)
        self._ring.fill(MEL_SILENCE_LOG10)

    def push_step_waveform(self, step_wave: np.ndarray) -> np.ndarray:
        """Ingests one control step of PCM samples (``1600`` @ 48 kHz) and returns ``(64, 16, 1)`` float32."""
        chunk = np.asarray(step_wave, dtype=np.float32).reshape(-1)
        if chunk.size != self.samples_per_step:
            raise ValueError(
                f"CausalMelStream expects {self.samples_per_step} samples per 30 Hz tick; got {chunk.size}"
            )
        work = np.concatenate([self._tail, chunk], axis=0)
        cols = _causal_stft_logmel_columns(work, sr=self.sr)
        if cols.shape[1] != MEL_STEP_COLS:
            raise RuntimeError(f"Expected {MEL_STEP_COLS} Mel columns, got {cols.shape[1]}")
        self._tail = work[-STFT_LEFT_PAD:].copy()
        self._ring = np.concatenate([self._ring[:, MEL_STEP_COLS:], cols], axis=1)
        return self._ring[:, :, None].copy()

    @property
    def current_frame(self) -> np.ndarray:
        return self._ring[:, :, None].copy()
