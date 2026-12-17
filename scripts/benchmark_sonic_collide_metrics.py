"""Streaming encoded-PCM metrics and deterministic channel digests."""
from __future__ import annotations

import hashlib
import math
import wave

import numpy as np

WINDOW_S = 0.025
SILENCE_DBFS = -80.0
SAMPLE_RATE = 48000


def _dbfs(value):
    return 20.0 * math.log10(value) if value > 0.0 else -math.inf


class PCMMetrics:
    """Incrementally aggregate 25 ms blocks with fixed channel state."""

    def __init__(self, channels, sample_rate=SAMPLE_RATE, duration_s=None,
                 event_start_s=None):
        width = max(1, round(sample_rate * WINDOW_S))
        limit = math.ceil(duration_s * sample_rate) if duration_s else None
        self.width = width
        self.limit = limit
        self.squares = np.zeros(channels)
        self.sums = np.zeros(channels)
        self.counts = np.zeros(channels, dtype=np.int64)
        self.peaks = np.zeros(channels)
        self.zeroes = np.zeros(channels, dtype=np.int64)
        self.active_squares = np.zeros(channels)
        self.active_counts = np.zeros(channels, dtype=np.int64)
        self.remainder = np.empty((channels, 0), dtype=np.float64)
        self.position = 0
        self.channels = channels
        self.digests = [hashlib.sha256() for _ in range(channels)]
        self.cross_square = 0.0
        self.event_sample = (None if event_start_s is None else round(
            event_start_s * sample_rate))
        self.pre_event_peak = 0.0
        self.response_sample = None

    def add(self, block):
        pcm = np.asarray(block, dtype=np.float64)
        self._validate(pcm)
        self._hash(pcm)
        old_remainder = self.remainder.shape[1]
        if old_remainder:
            pcm = np.concatenate((self.remainder, pcm), axis=1)
        stop = pcm.shape[1] // self.width * self.width
        self._accumulate(pcm[:, :stop])
        self.remainder = pcm[:, stop:].copy()
        self.position += np.asarray(block).shape[1]

    def _accumulate(self, pcm):
        for start in range(0, pcm.shape[1], self.width):
            window = pcm[:, start:start + self.width]
            self._accumulate_window(window)

    def _accumulate_window(self, window):
        count = window.shape[1]
        self._record_causality(window)
        squares = np.sum(window ** 2, axis=1)
        peaks = np.max(np.abs(window), axis=1)
        self.squares += squares
        self.sums += np.sum(window, axis=1)
        self.counts += count
        self.peaks = np.maximum(self.peaks, peaks)
        self.zeroes += np.sum(window == 0, axis=1)
        rms = np.sqrt(squares / count)
        active = rms >= 10.0 ** (SILENCE_DBFS / 20.0)
        self.active_squares[active] += squares[active]
        self.active_counts[active] += count
        if self.channels == 2:
            self.cross_square += float(np.sum(window[0] * window[1]))

    def _record_causality(self, window):
        if self.event_sample is None:
            return
        first = int(self.counts[0])
        stop = first + window.shape[1]
        if first < self.event_sample:
            end = min(stop, self.event_sample) - first
            peak = float(np.max(np.abs(window[:, :end])))
            self.pre_event_peak = max(self.pre_event_peak, peak)
        self._record_response(window, first)

    def _record_response(self, window, first):
        if self.response_sample is not None or first >= (
                self.event_sample + window.shape[1]):
            return
        offset = max(0, self.event_sample - first)
        active = np.flatnonzero(np.any(np.abs(window[:, offset:]) > 1.0e-12,
                                      axis=0))
        if active.size:
            self.response_sample = first + offset + int(active[0])

    def _validate(self, pcm):
        self._validate_shape(pcm)
        self._validate_duration(pcm)

    def _validate_shape(self, pcm):
        if pcm.ndim != 2 or pcm.shape[0] != self.channels:
            raise ValueError("PCM block must be (ordered channels, samples)")
        if not np.isfinite(pcm).all():
            raise ValueError("non-finite PCM")

    def _validate_duration(self, pcm):
        if self.limit is not None and self.position + pcm.shape[1] > self.limit:
            raise ValueError("PCM exceeds declared duration")

    def _hash(self, pcm):
        for channel in range(self.channels):
            self.digests[channel].update(
                np.rint(pcm[channel] * 32768.0).clip(
                    -32768, 32767).astype("<i2").tobytes())

    def finish(self):
        if self.remainder.shape[1]:
            self._accumulate_window(self.remainder)
            self.remainder = np.empty(
                (self.channels, 0), dtype=np.float64)
        return pcm_report(self)


def _channel_report(metrics, channel):
    count = int(metrics.counts[channel])
    peak = float(metrics.peaks[channel])
    active_count = int(metrics.active_counts[channel])
    return {
        "peak": peak,
        "peak_dbfs": _dbfs(peak),
        "full_rms": _rms(metrics.squares[channel], count),
        "gated_rms_dbfs": _dbfs(
            _rms(metrics.active_squares[channel], active_count)),
        "gated_fraction": active_count / count if count else 0.0,
        "zero_fraction": (float(metrics.zeroes[channel]) / count
                          if count else 0.0),
    }


def _rms(squares, count):
    return math.sqrt(float(squares) / count) if count else 0.0


def _channel_correlation(metrics):
    if metrics.channels != 2 or metrics.counts[0] == 0:
        return None
    count = int(metrics.counts[0])
    left, right = metrics.sums
    left_var = _centered_square(metrics.squares[0], left, count)
    right_var = _centered_square(metrics.squares[1], right, count)
    scale = math.sqrt(left_var * right_var)
    if scale <= 0.0:
        return None
    covariance = metrics.cross_square - left * right / count
    return covariance / scale


def _centered_square(squares, total, count):
    return max(0.0, float(squares) - float(total) ** 2 / count)


def pcm_report(metrics):
    """Return scalar summaries without retaining per-window diagnostics."""
    channels = _report_channels(metrics.channels)
    per_channel = []
    for channel in channels:
        per_channel.append(_channel_report(metrics, channel))
    active_squares = np.sum(metrics.active_squares[channels])
    active_count = np.sum(metrics.active_counts[channels])
    return {"samples": metrics.position, "channels": len(channels),
             "sha256": [digest.hexdigest() for digest in metrics.digests],
             "channel_correlation": _channel_correlation(metrics),
             "per_channel": per_channel,
            "peak": max(item["peak"] for item in per_channel),
             "peak_dbfs": max(item["peak_dbfs"] for item in per_channel),
             "causality": {
                 "event_start_s": (metrics.event_sample / SAMPLE_RATE
                                   if metrics.event_sample is not None
                                   else None),
                 "pre_event_peak": metrics.pre_event_peak,
                 "response_latency_s": (
                     (metrics.response_sample - metrics.event_sample)
                     / SAMPLE_RATE
                     if metrics.response_sample is not None else None)},
             "gated": {"rms_dbfs": _dbfs(
                _rms(active_squares, active_count))}}


def _report_channels(count):
    return [count] if count == 1 else [0, 1]


def iter_wav_pcm(path):
    """Yield bounded stereo/interleaved PCM16 blocks as normalized arrays."""
    with wave.open(str(path), "rb") as wav:
        _validate_wav(wav)
        channels = wav.getnchannels()
        while frames := wav.readframes(4096):
            block = np.frombuffer(frames, dtype="<i2").reshape(
                -1, channels).T.astype(np.float32) / 32768.0
            yield block


def _validate_wav(wav):
    if wav.getsampwidth() != 2:
        raise ValueError("benchmark requires PCM16 WAV")
    if wav.getframerate() != SAMPLE_RATE:
        raise ValueError("benchmark requires 48 kHz WAV")


def measure_wav(path, duration_s, event_start_s=None):
    metrics = PCMMetrics(2, duration_s=duration_s,
                         event_start_s=event_start_s)
    for block in iter_wav_pcm(path):
        metrics.add(block)
    result = metrics.finish()
    result["peak_dbfs"] = _dbfs(result["peak"])
    return result
