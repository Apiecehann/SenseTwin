"""Deterministic zero-mean unit-variance band-limited surface texture."""
from __future__ import annotations

import hashlib
import math
import numpy as np
from ..core.filters import firwin, fftconvolve

from ..core.constants import C_AIR, SR

STATION_COUNT = 16384
MAX_TAPS = 2049
RETARDED_CONTEXT = 96000


def source_seed(source_id, segment_id, member_a="", member_b="",
                port_a="", port_b="", channel=0):
    """Stable source/segment/canonical-pair/contact realization identity."""
    values = (source_id, segment_id, member_a, member_b,
              port_a, port_b, channel)
    payload = "\0".join(str(value) for value in values).encode()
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


def texture_kernel(cutoff_hz, sr):
    """Unit-gain, zero-DC FIR with theoretical output variance one."""
    taps = min(MAX_TAPS, max(65, int(sr / max(cutoff_hz, 20.0)) | 1))
    kernel = firwin(taps, min(cutoff_hz, 0.45 * sr), fs=sr)
    kernel -= np.mean(kernel)
    return kernel / math.sqrt(float(np.sum(kernel ** 2)))


def texture_window(seed, start, stop, cutoff_hz, sr=SR, pad=2048,
                   stations=None):
    """Filter absolute stations with deterministic symmetric context."""
    del stations
    if stop <= start:
        return np.empty(0)
    kernel = texture_kernel(cutoff_hz, sr)
    margin = (len(kernel) - 1) // 2
    pad = max(int(pad), margin)
    first = start - pad
    indices = np.arange(first, stop + pad, dtype=np.int64)
    values = station_values(seed, indices)
    filtered = fftconvolve(values, kernel, mode="same")
    return filtered[pad:pad + stop - start]


def bounded_texture_window(seed, start, stop, cutoff_hz, sr, *, pad,
                           stations, grain_depth, available):
    """Compatibility entry: the statistical field needs no envelope bound."""
    del grain_depth, available
    return texture_window(seed, start, stop, cutoff_hz, sr, pad=pad,
                          stations=stations)


def grain_modulation(seed, start, count, depth, available):
    """Independent smooth zero-mean roughness process, never an envelope."""
    del depth, available
    return texture_window(seed, start, start + count, 300.0, SR, pad=96)


def microphone_phase(texture, start, source, listener, sr=SR, origin_sample=0):
    """Fractional retarded sampling with moving source and current receiver."""
    if listener is None:
        return np.asarray(texture, dtype=float)
    count = len(texture)
    local = np.arange(start, start + count, dtype=float)
    absolute = local + origin_sample
    distance, retarded = _retarded_geometry(
        absolute, start, source, listener, sr, origin_sample)
    sample_local = retarded - origin_sample - start
    values = np.interp(sample_local, np.arange(count), texture,
                       left=0.0, right=0.0)
    return values / np.maximum(distance, 1.e-6)


def _retarded_geometry(absolute, start, source, listener, sr, origin):
    retarded = absolute.astype(float).copy()
    receiver = np.broadcast_to(
        listener.receiver_at(absolute / sr), (len(absolute), 3))
    distance = np.zeros(len(absolute))
    for _ in range(4):
        positions = _source_at(source, retarded - origin - start)
        distance = np.maximum(np.linalg.norm(positions - receiver, axis=1),
                              1.e-6)
        retarded = absolute - distance * sr / C_AIR
    return distance, retarded


def _source_at(source, samples):
    if callable(source):
        return np.asarray(source(samples / SR), dtype=float)
    values = np.asarray(source, dtype=float)
    if values.ndim == 1:
        return np.broadcast_to(values, (len(samples), 3))
    axis = np.arange(len(values))
    return np.column_stack([
        np.interp(samples, axis, values[:, component])
        for component in range(3)])
