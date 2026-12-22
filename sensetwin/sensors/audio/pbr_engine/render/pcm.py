"""Incremental, atomically published stereo PCM output."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import wave

import numpy as np

from ..core.numeric import numeric


def record_delivery(target, values):
    """Merge native overload statistics into one delivery ledger."""
    if values is None or not values.size:
        return
    peak, count, energy, overload = numeric(988, (), values, 4)
    target.pre_clip_peak = max(target.pre_clip_peak, float(peak))
    target.clipped_samples += int(count)
    target.sample_energy += float(energy)
    target.clipped_energy += float(overload)


def _quantize(values):
    bits = values.itemsize * 8 if values.dtype.kind == "f" else 64
    raw = numeric(991, (bits,), values.T, values.size + 1)
    pcm = raw[:-1].astype("<i2").reshape(values.T.shape)
    return pcm, float(raw[-1])


class OrderedPCMWriter:
    """Write consecutive windows to a sibling temporary wave file."""

    def __init__(self, path, channels: int, sample_rate: int = 48000) -> None:
        self.path = Path(path)
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.sample_count = 0
        self.peak = 0.0
        self.pre_clip_peak = 0.0
        self.clipped_samples = 0
        self.sample_energy = 0.0
        self.clipped_energy = 0.0
        self._temporary = None
        self._wave = None
        self._published = False
        self.on_pcm = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".partial",
            dir=self.path.parent)
        os.close(handle)
        self._temporary = Path(name)
        self._wave = wave.open(str(self._temporary), "wb")
        self._wave.setparams((self.channels, 2, self.sample_rate, 0,
                              "NONE", "not compressed"))
        return self

    def write_window(self, audio, start_sample: int) -> None:
        """Write one finite [channels, samples] window at its exact offset."""
        if start_sample != self.sample_count:
            raise ValueError("PCM windows must be consecutive and ordered")
        values = _window_values(audio, self.channels)
        record_delivery(self, values)
        pcm, peak = _quantize(values)
        self._wave.writeframes(pcm.tobytes())
        self.sample_count += pcm.shape[0]
        self.peak = max(self.peak, peak)
        if self.on_pcm is not None:
            self.on_pcm(pcm)

    def delivery_statistics(self) -> dict:
        """Return pre-clip and final-delivery overload scalars."""
        count = self.sample_count * self.channels
        return {"physical_pre_clip_peak": self.pre_clip_peak,
                "delivery_peak": self.peak,
                "clipped_sample_fraction": (
                    self.clipped_samples / count if count else 0.0),
                "clipped_energy_fraction": (
                    self.clipped_energy / self.sample_energy
                    if self.sample_energy else 0.0),
                "clipped_sample_count": self.clipped_samples}

    def commit(self) -> None:
        """Close and atomically replace the destination after full success."""
        if self._wave is None or self._published:
            raise RuntimeError("PCM writer is not active")
        self._wave.close()
        self._wave = None
        os.replace(self._temporary, self.path)
        self._published = True

    def __exit__(self, kind, value, traceback):
        if self._wave is not None:
            self._wave.close()
            self._wave = None
        if self._temporary is not None and self._temporary.exists():
            self._temporary.unlink()
        return False


def _window_values(audio, channels):
    values = np.asarray(audio)
    if values.ndim != 2 or values.shape[0] != channels:
        raise ValueError("PCM window must be [channels, samples]")
    _require_finite(values)
    return values


def _require_finite(values) -> None:
    if not np.isfinite(values).all():
        raise ValueError("PCM window contains non-finite samples")
