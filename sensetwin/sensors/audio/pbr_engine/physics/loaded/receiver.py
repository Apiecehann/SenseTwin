"""Held receiver radiation from loaded contacts."""
from __future__ import annotations

import math
import numpy as np

from .receiver_loaded import _loaded_segment
from .receiver_prep import (
    _apply_patch_radiation,
    _free_segment,
    _receiver_event_windows,
)


def held_receiver(audio, plan, pulses, sr):
    if not math.isfinite(sr) or sr <= 0:
        raise ValueError("Sample rate must be finite and positive")
    bank = plan.body_b
    omega = 2.0 * np.pi * bank.frequency_hz
    n_modes = len(omega)
    total_len = len(audio)
    if n_modes == 0 or total_len == 0 or plan.punch_mass_kg <= 0.0:
        return
    gamma = np.log(1000.0) / bank.rt60_s
    inv_sqrt_m = 1.0 / np.sqrt(bank.mass_kg)
    stiffness = np.diag(np.r_[omega ** 2 + gamma ** 2, 0.0])
    damping = np.diag(np.r_[2.0 * gamma, 0.0])
    readout = bank.gain_rad * inv_sqrt_m
    quadrature = (
        np.zeros(n_modes, dtype=float)
        if bank.quadrature_gain is None
        else bank.quadrature_gain * inv_sqrt_m
    )
    n = n_modes + 1
    inv_sqrt_punch = 1.0 / math.sqrt(plan.punch_mass_kg)

    event_specs, hold_spans, breaks = _receiver_event_windows(plan, pulses, sr, total_len, bank, inv_sqrt_m)
    if not event_specs:
        return

    # Single chronological slab state across ALL events and holds.
    state = np.zeros(2 * n, dtype=float)
    was_loaded = False
    active_hold_ev: int | None = None
    origin = np.zeros(2 * n, dtype=float)
    # Accumulate covered-patch pressure per engaged_radius_m for causal disk-delay radiation.
    patch_buffers: dict[float, np.ndarray] = {}

    for left, right in zip(breaks, breaks[1:]):
        if right <= left:
            continue
        # Find active forcing events on [left, right).
        forcing_evs = [idx for idx, sp in enumerate(event_specs) if sp["g_start"] <= left < sp["g_end"]]
        # Find active hold (chronologically latest-starting overlapping hold, independent of input order).
        hold_match = None
        for h_a, h_b, _ct, p_h, comp_h, ev_idx in hold_spans:
            if h_a <= left < h_b:
                hold_match = (p_h, comp_h, ev_idx)
        normal = hold_match[0] if hold_match is not None else 0.0

        # Fast exact analytical path for unforced, unloaded free-vibration intervals.
        if not forcing_evs and normal <= 0.0:
            was_loaded = False
            active_hold_ev = None
            _free_segment(state, origin, audio, left, right, omega, gamma, readout, quadrature, sr)
            continue

        state, origin, was_loaded, active_hold_ev = _loaded_segment(
            state, origin, audio, left, right, plan, event_specs, forcing_evs,
            hold_match, stiffness, damping, inv_sqrt_punch, patch_buffers,
            n, n_modes, sr, omega, readout, quadrature, was_loaded, active_hold_ev)

    _apply_patch_radiation(audio, patch_buffers, sr, total_len)
