"""Causal work renewals and compact waves in square-root joules."""
import math

import numpy as np
from ...core.filters import butter, sosfilt

from .modes import _filter_duration


def accumulated(work, arrivals):
    """Include the arrival sample, never the rest of its waiting interval."""
    if not len(arrivals):
        return np.empty(0)
    starts = np.r_[0, arrivals[:-1] + 1]
    return np.add.reduceat(work[:arrivals[-1] + 1], starts)


def crossings(work, slopes):
    """Release the stored work at each net signed renewal."""
    drive = np.zeros_like(work, dtype=float)
    at = np.flatnonzero(slopes)
    drive[at] = np.copysign(np.sqrt(accumulated(work, at)), slopes[at])
    return drive


def band_pulse(band, sr):
    """Fixed finite wave shape from the material band, independent of input."""
    sos = butter(3, band, btype="bandpass", fs=sr, output="sos")
    length, _ = _filter_duration(sos, sr, band[0])
    pulse = np.zeros(length)
    pulse[0] = 1.
    return sosfilt(sos, pulse)


def _phase_pair(pulse):
    first = np.r_[pulse, 0.]
    first /= np.linalg.norm(first)
    second = np.r_[0., pulse]
    second -= first * (first @ second)
    return first, second / np.linalg.norm(second)


def _direction(state, pair, signed):
    preferred, delayed = pair
    sign = math.copysign(1., signed)
    opening = sign * (state @ preferred)
    if opening >= 0:
        return opening, sign * preferred
    # Rotate an opposing impulse toward the other phase. Its projection
    # against motion is then at most the incoming amplitude in magnitude.
    phase = state @ delayed
    if abs(phase) <= 64 * np.finfo(float).eps * np.linalg.norm(state):
        phase = signed
    ratio = math.hypot(signed, opening)
    direction = ((signed / ratio) * preferred
                 + math.copysign(opening / ratio, phase) * delayed)
    return state @ direction, direction


def _inject(state, pair, signed):
    before, direction = _direction(state, pair, signed)
    after = math.hypot(before, signed)
    jump = after - before
    if before > 0:
        jump = signed * (signed / (after + before))
    state += jump * direction


def compact_wave(*streams):
    """Shift a common delay line. Incoming drives are signed packet roots."""
    pairs = [_phase_pair(pulse) for _, pulse in streams]
    length = max(len(first) for first, _ in pairs)
    count = len(streams[0][0])
    delay = np.zeros(count + length)
    drives = np.stack([drive for drive, _ in streams])
    for at, port in np.argwhere(drives.T):
        pair = pairs[port]
        state = delay[at:at + len(pair[0])]
        _inject(state, pair, drives[port, at])
    return delay[:count]


def packet_train(count, packets):
    """One compact emitter driven by sparse, variable-duration impulses."""
    length = max(len(pulse) for _, _, pulse in packets)
    delay = np.zeros(count + length + 1)
    for at, signed, pulse in sorted(packets, key=lambda p: p[0]):
        state = delay[at:at + len(pulse) + 1]
        _inject(state, _phase_pair(pulse), signed)
    return delay[:count]
