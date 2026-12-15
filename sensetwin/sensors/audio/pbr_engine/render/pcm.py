"""Incremental, atomically published stereo PCM output."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import wave

import numpy as np


class OrderedPCMWriter:
    """Write consecutive windows to a sibling temporary wave file."""

    def __init__(self, path, channels: int, sample_rate: int = 48000) -> None:
        self.path = Path(path)
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.sample_count = 0
        self.peak = 0.0
        self._temporary = None
        self._wave = None
        self._published = False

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
        clipped = np.clip(values.T, -1.0, 1.0)
        pcm = np.rint(clipped * 32767.0).astype("<i2")
        self._wave.writeframes(pcm.tobytes())
        self.sample_count += pcm.shape[0]
        if pcm.size:
            self.peak = max(self.peak, float(np.max(np.abs(
                pcm.astype(np.float32)))) / 32768.0)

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
