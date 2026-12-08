"""Contact work metering, measured drive packets and seeds."""
from __future__ import annotations

import math
import numpy as np
import zlib
from dataclasses import replace
from scipy.signal import lfilter
from typing import Any

from .regex import SR
from ..core.observation import DiscreteStrikeEvent
from .dsp import (
    _causal_hold_to_48k,
    _causal_one_pole_lp,
    _causal_stream_48k,
    _mute_outside,
)


def _release_contact_work(watts, active, tau_s):
    """Spend metered work over sustained contact and discard credit on release."""
    result = np.zeros_like(watts)
    edges = np.flatnonzero(np.diff(active.astype(np.int8), prepend=0, append=0))
    for start, stop in edges.reshape(-1, 2):
        result[start:stop] = _causal_one_pole_lp(watts[start:stop], tau_s)
    return result

def _partition_contact_meter(watts, events, release_s):
    """Reserve event joules before releasing continuous work from a causal reservoir."""
    residual = np.empty_like(watts)
    alpha = -math.expm1(-1/(SR*release_s))
    pole = 1.-alpha
    state = 0.  # filter state in watts; state/alpha is unspent sample work
    start = 0
    funded = []
    for event in sorted(events, key=lambda e: e.time_s):
        at = int(round(event.time_s*SR))
        if not 0 <= at < len(watts):
            continue
        if at > start:
            residual[start:at], final = lfilter([alpha], [1., -pole], watts[start:at], zi=[state])
            state = final[0]
        # State includes carried credit. Multiple events at one sample see
        # the same arrival exactly once through the residual filter state.
        available = max(0., watts[at]+state/alpha)
        debit = min(available, event.energy_j*SR)
        if debit > 0:
            ratio = math.sqrt(debit/(event.energy_j*SR))
            velocity = None if event.v_impact_m_s is None else event.v_impact_m_s*ratio
            funded.append(replace(event, energy_j=debit/SR, v_impact_m_s=velocity))
        state -= alpha*debit
        start = at
    if start < len(watts):
        residual[start:], _ = lfilter([alpha], [1., -pole], watts[start:], zi=[state])
    return np.maximum(residual, 0.), funded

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
    ld = np.maximum(np.where(np.isfinite(load_arr), np.asarray(load_arr, dtype=np.float64), 0.0), 0.0)
    return np.where(ld > knee_n, knee_n * (1.0 + np.log(np.maximum(ld / knee_n, 1.0))), ld)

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
