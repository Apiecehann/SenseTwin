"""Sliding-load debouncing."""
from __future__ import annotations

import math
import numpy as np


def causal_debounce_sliding_load(
    times_s: np.ndarray,
    raw_load_n: np.ndarray,
    slip_speed_m_s: np.ndarray,
    contact_gap_m: np.ndarray | None,
    gap_tol_m: float = 0.0018,
    liftoff_gap_m: float = 0.0020,
    hold_tau_s: float = 0.260,
    motion_threshold: float | np.ndarray = 0.0025,
) -> tuple[np.ndarray, np.ndarray]:
    """Same-pair causal contact-gap debouncing & penalty-flicker smoothing for continuous friction.

    Eliminates 15..30 Hz PhysX penalty-contact sawtooth modulation (50% zero-load penalty flicker)
    via causal asymmetric slew while `gap <= gap_tol_m`, while cutting excitation IMMEDIATELY to 0.0
    upon verified separation (`gap > liftoff_gap_m`).
    """
    n = len(times_s)
    out_load = np.zeros(n, dtype=np.float64)
    bridged = np.zeros(n, dtype=bool)
    if n == 0:
        return out_load, bridged

    had_real_load = False
    trailing_load = 0.0
    dropout_frames = 0
    last_t = float(times_s[0])
    moving = np.isfinite(slip_speed_m_s) & (np.abs(slip_speed_m_s) > motion_threshold)

    for k in range(n):
        tk = float(times_s[k])
        dt = max(tk - last_t, 1.0e-4)
        last_t = tk
        raw_val = float(raw_load_n[k])
        raw_ld = max(raw_val, 0.0) if math.isfinite(raw_val) else 0.0
        ld = raw_ld
        gap_measured = contact_gap_m is not None and math.isfinite(float(contact_gap_m[k]))
        gap = float(contact_gap_m[k]) if gap_measured else (0.0 if raw_ld > 0.02 else 0.05)

        # Verified separation takes precedence over residual sub-threshold contact noise.
        if gap_measured and gap > liftoff_gap_m and raw_ld <= 0.25:
            had_real_load = False
            trailing_load = 0.0
            dropout_frames = 0
            out_load[k] = 0.0
            continue
        if raw_ld > 0.16:
            dropout_frames = 0
            if not had_real_load or trailing_load <= 0.05:
                trailing_load = ld
            else:
                alpha_up = 1.0 - math.exp(-dt / 0.040)
                alpha_dn = 1.0 - math.exp(-dt / 0.150)
                a_slew = alpha_up if ld >= trailing_load else alpha_dn
                trailing_load += a_slew * (ld - trailing_load)
            had_real_load = True
            out_load[k] = trailing_load
        elif had_real_load and moving[k] and (
            (gap_measured and gap <= gap_tol_m)
            or (not gap_measured and dropout_frames < 2)
        ):
            dropout_frames += 1
            trailing_load *= math.exp(-dt / max(hold_tau_s, 0.040))
            out_load[k] = trailing_load
            bridged[k] = True
        else:
            dropout_frames += 1
            trailing_load *= math.exp(-dt / 0.025)
            out_load[k] = ld

    return out_load, bridged
