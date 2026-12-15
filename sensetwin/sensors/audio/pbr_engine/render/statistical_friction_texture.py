"""Deterministic bounded statistical surface texture and microphone phases."""
from __future__ import annotations

import hashlib
import math
import numpy as np
from scipy.signal import firwin, fftconvolve
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ..core.constants import C_AIR, SR

STATION_COUNT = 16384
_MAX_FACETS = 64
MAX_TAPS = 2049


def source_seed(source_id, segment_id, channel=0):
    """Stable seed independent of window order, seeking or process hash."""
    payload = f"{source_id}\0{segment_id}\0{channel}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def station_noise(seed, count=STATION_COUNT):
    """SplitMix64 counter PRNG evaluated at absolute station indices."""
    indices = np.arange(count, dtype=np.uint64) + np.uint64(seed)
    values = _mix(indices + np.uint64(0x9E3779B97F4A7C15))
    first = (values >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    values = _mix(values + np.uint64(0x9E3779B97F4A7C15))
    second = (values >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    radius = np.sqrt(-2.0 * np.log(np.maximum(first, 1.e-15)))
    return radius * np.cos(2.0 * math.pi * second)


def _mix(values):
    mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(
        0xBF58476D1CE4E5B9) & mask
    values = (values ^ (values >> np.uint64(27))) * np.uint64(
        0x94D049BB133111EB) & mask
    return values ^ (values >> np.uint64(31))


def texture_window(seed, start, stop, cutoff_hz, sr=SR, pad=2048,
                   stations=None):
    """Filter absolute tiled stations with deterministic symmetric context."""
    first, last = start - pad, stop + pad
    count = last - first
    indices = np.arange(first, last, dtype=np.int64)
    station_indices = indices % STATION_COUNT
    values = _station_values(seed, stations)[station_indices]
    taps = min(MAX_TAPS, max(65, int(sr / max(cutoff_hz, 20.0)) | 1))
    kernel = firwin(taps, min(cutoff_hz, 0.45 * sr), fs=sr)
    filtered = fftconvolve(values, kernel, mode="same")
    return filtered[pad:pad + stop - start]


def bounded_texture_window(seed, start, stop, cutoff_hz, sr, *, pad,
                           stations, grain_depth, available):
    """Peak-bound the local asperity field around each absolute sample."""
    margin = (MAX_TAPS - 1) // 2
    first = start - margin
    count = stop - start + 2 * margin
    texture = texture_window(
        seed, first, first + count, cutoff_hz, sr, pad=pad, stations=stations)
    grain = grain_modulation(
        seed ^ 0xD1B54A32D192ED03, first, count, grain_depth, available)
    texture = asperity_modulation(texture * grain)
    peak = maximum_filter1d(np.abs(texture), MAX_TAPS, mode="nearest")
    bounded = texture / np.maximum(peak, 1.e-12)
    return bounded[margin:margin + stop - start]


def grain_modulation(seed, start, count, depth, available):
    """Use grain only when available; flat fallback is renormalized."""
    if not available or depth <= 0.0:
        return np.ones(count)
    stations = (np.arange(start, start + count) % STATION_COUNT)
    smooth = gaussian_filter1d(station_noise(seed), 24.0, mode="wrap")
    values = np.clip(1.0 + depth * smooth[stations], 0.05, None)
    return values / max(float(np.mean(values)), 1.e-12)


def asperity_modulation(texture):
    """Shape deterministic surface energy into intermittent slip bursts."""
    return np.sign(texture) * np.abs(texture) ** 2


def microphone_phase(texture, start, source, listener, sr=SR, origin_sample=0):
    """Sample retarded texture for one microphone without travel history."""
    if listener is None:
        return texture
    count = len(texture)
    local = np.arange(start, start + count, dtype=float)
    indices = local + origin_sample
    distance = _distances(indices, source, listener, sr)
    retarded = indices - distance * sr / C_AIR
    sample_local = retarded - origin_sample - start
    return np.interp(sample_local, np.arange(count), texture,
                     left=0.0, right=0.0) / np.maximum(distance, 1.e-6)


def _distances(indices, source, listener, sr):
    retarded_t = indices / sr
    distance = np.zeros(len(indices))
    for _ in range(2):
        positions = np.broadcast_to(
            listener.receiver_at(retarded_t), (len(indices), 3))
        delta = np.asarray(source) - positions
        distance = np.maximum(np.linalg.norm(delta, axis=1), 1.e-6)
        retarded_t = (indices - distance) / sr
    return distance


def _station_values(seed, stations):
    return station_noise(seed) if stations is None else stations
