"""Contact work metering, measured drive packets and seeds."""
from __future__ import annotations

import math
import numpy as np
import zlib
from dataclasses import replace
from ..core.numeric import numeric
from typing import Any

from .regex import SR
from ..core.observation import DiscreteStrikeEvent
from .dsp import (
    _causal_hold_to_48k,
    _causal_stream_48k,
    _mute_outside,
)


def _release_contact_work(watts, active, tau_s):
    """Spend metered work over sustained contact and discard credit on release."""
    if not len(watts):
        return np.zeros_like(watts)
    data = np.concatenate((watts, active))
    return numeric(663, (tau_s, SR), data, len(watts))


def _funded(event, energy, ratio):
    velocity = event.v_impact_m_s
    if velocity is not None:
        velocity *= ratio
    return replace(event, energy_j=energy, v_impact_m_s=velocity)


def _ordered_events(events, count):
    for event in sorted(events, key=lambda e: e.time_s):
        sample = int(round(event.time_s * SR))
        if 0 <= sample < count:
            yield sample, event


def _partition_contact_meter(watts, events, release_s):
    """Reserve discrete-event work before continuous release."""
    n = len(watts)
    if not n:
        return np.empty_like(watts), []
    ordered = list(_ordered_events(events, n))
    params = [SR, release_s]
    for sample, event in ordered:
        params.extend((sample, event.energy_j))
    data = numeric(666, params, watts, n + 2 * len(ordered))
    debits = data[n:].reshape(-1, 2)
    funded = [
        _funded(event, energy, ratio)
        for (_, event), (energy, ratio) in zip(ordered, debits)
        if energy > 0.
    ]
    return data[:n], funded


def _deterministic_physical_seed(
    setup_tokens: Any = None,
    *legacy_args: Any,
) -> int:
    """Compute a strictly causal deterministic seed purely from immutable initial setup.

    Never depends on clip duration, sample count, future telemetry values, or task/variant labels.
    """
    if isinstance(setup_tokens, (int, float)) and legacy_args:
        # Backward-compatible signature guard: ignore duration/telemetry suffix arguments.
        sig = ("physical_setup",)
    else:
        sig = setup_tokens if setup_tokens is not None else ("physical_setup",)
    return 2026 + (zlib.crc32(repr(sig).encode("utf-8")) % 10000)

def _compress_heavy_load(load_arr: np.ndarray, knee_n: float = 5.0) -> np.ndarray:
    """Logarithmic heavy-preload compression above `knee_n` so rail/groove slides never clip while preserving light strokes."""
    if not math.isfinite(knee_n) or knee_n <= 0.0:
        raise ValueError(f"knee_n must be finite and positive, got {knee_n!r}")
    load = np.asarray(load_arr, dtype=float)
    if not load.size:
        return load.copy()
    return numeric(662, (knee_n,), load, load.size).reshape(load.shape)


def _contact_live(times_s, active, n_samples) -> np.ndarray:
    """48 kHz gate flag of one contact-active channel."""
    return (_causal_hold_to_48k(
        times_s, np.asarray(active, dtype=np.float64), n_samples) > 0.5)


def _contact_streams(times_s, n_samples, load, travel, slip, active, tau_s):
    """Load, travel and slip streams of one contact, muted outside its gate."""
    live = _contact_live(times_s, active, n_samples)
    return tuple(
        _mute_outside(_causal_stream_48k(times_s, values, n_samples, tau_s),
                      live)
        for values in (load, travel, slip))

def _drive_packets(ctx, threshold: float = 1.0e-8):
    """Measured drive impulse packets inside the causal clip window."""
    hits = [int(i) for i in np.flatnonzero(ctx.ee_d > threshold)]
    return [(float(ctx.t_d[i]), float(ctx.ee_d[i])) for i in hits
            if 0.0 <= float(ctx.t_d[i]) < ctx.duration_s]


def _drive_strikes(ctx, role: str, threshold: float = 1.0e-8):
    """Measured drive impulses as discrete strike events of one role."""
    return [DiscreteStrikeEvent(time_s=at, energy_j=energy, event_role=role)
            for at, energy in _drive_packets(ctx, threshold)]
