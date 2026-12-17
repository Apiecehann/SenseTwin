"""Additive microphone projection without pre-delivery limiting."""
from __future__ import annotations

import math
import numpy as np

from ..core.constants import C_AIR
from .statistical_friction_activity import position_track
from .statistical_friction_texture import (
    MAX_TAPS, RETARDED_CONTEXT, microphone_phase,
)


def commit_pressure(pcm, start, pressure, positions, listeners, sample_rate,
                    origin, pre_samples):
    """Add one source fragment only to its owned half-open PCM interval."""
    values = np.asarray(pressure, dtype=float)
    sources = np.asarray(positions, dtype=float)
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(sources)):
        raise ValueError("Statistical pressure and positions must be finite")
    if sources.shape != (len(values), 3):
        raise ValueError("Source positions must align with pressure context")
    stop = start + len(values) - pre_samples
    core = _project(values, start - pre_samples, sources, listeners,
                    sample_rate, origin, pre_samples)
    pcm[start:stop] += core
    return core


def _project(values, texture_start, positions, listeners, sample_rate,
             origin, pre_samples):
    if not listeners:
        return values[pre_samples:, None]
    channels = tuple(microphone_phase(
        values, texture_start, positions, listener, sample_rate,
        origin_sample=origin) [pre_samples:] for listener in listeners)
    return np.stack(channels, axis=1)


def validate_propagation(contact, start, count, listeners, sr, origin):
    """Reject delays that cannot fit the bounded retarded context."""
    if not listeners:
        return
    positions = position_track(contact, start, start + count, sr)
    times = (np.arange(start, start + count) + origin) / sr
    for listener in listeners:
        _validate_listener_delay(positions, times, listener, sr)


def _validate_listener_delay(positions, times, listener, sr):
    receiver = np.broadcast_to(listener.receiver_at(times), (len(times), 3))
    distance = float(np.max(np.linalg.norm(positions - receiver, axis=1)))
    required = math.ceil(distance * sr / C_AIR) + MAX_TAPS
    if required > RETARDED_CONTEXT:
        raise ValueError("Propagation delay exceeds bounded context")
