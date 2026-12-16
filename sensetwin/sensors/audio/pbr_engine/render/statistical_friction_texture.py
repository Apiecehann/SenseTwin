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
_GRAIN_SIGMA = 24.0
_GRAIN_HALO = 4 * int(_GRAIN_SIGMA)


def source_seed(source_id, segment_id, channel=0):
    """Stable seed independent of window order, seeking or process hash."""
    payload = f"{source_id}\0{segment_id}\0{channel}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def station_noise(seed, count=STATION_COUNT):
    """Return one finite block from the absolute-index counter PRNG."""
    return station_values(seed, np.arange(count, dtype=np.int64))


def station_values(seed, indices):
    """Evaluate SplitMix64 at arbitrary absolute indices in O(indices)."""
    indices = np.asarray(indices, dtype=np.int64).astype(np.uint64)
    indices = indices + np.uint64(seed)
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
    """Filter absolute stations with deterministic symmetric context."""
    first, last = start - pad, stop + pad
    count = last - first
    indices = np.arange(first, last, dtype=np.int64)
    values = station_values(seed, indices)
    taps = min(MAX_TAPS, max(65, int(sr / max(cutoff_hz, 20.0)) | 1))
    kernel = firwin(taps, min(cutoff_hz, 0.45 * sr), fs=sr)
    filtered = fftconvolve(values, kernel, mode="same")
    return filtered[pad:pad + stop - start]


def bounded_texture_window(seed, start, stop, cutoff_hz, sr, *, pad,
                           stations, grain_depth, available):
    """Peak-bound the local asperity field around each absolute sample."""
    depth = float(np.clip(grain_depth, 0.0, np.nextafter(1.0, 0.0)))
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
    normalized = bounded[margin:margin + stop - start]
    return np.clip(1.0 + depth * normalized, 1.0 - depth, 1.0 + depth)


def grain_modulation(seed, start, count, depth, available):
    """Use local absolute-index grain; flat fallback stays at unity."""
    if not available or depth <= 0.0:
        return np.ones(count)
    first = start - _GRAIN_HALO
    field = station_values(seed, np.arange(
        first, first + count + 2 * _GRAIN_HALO, dtype=np.int64))
    smooth = gaussian_filter1d(field, _GRAIN_SIGMA, mode="nearest")
    smooth = smooth[_GRAIN_HALO:_GRAIN_HALO + count]
    return np.clip(1.0 + depth * smooth, 0.05, None)


def asperity_modulation(texture):
    """Preserve signed asperity detail without creating squared zero valleys."""
    return texture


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
