"""Causal resampling and smoothing helpers."""
from __future__ import annotations

import numpy as np
from ..core.numeric import numeric

from ..core.constants import SR


def _causal_zoh_at(
    t_src: np.ndarray,
    v_src: np.ndarray,
    t_q: np.ndarray,
    pre_val: float = 0.0,
) -> np.ndarray:
    if len(t_src) == 0 or len(t_q) == 0:
        return np.full(len(t_q), float(pre_val), dtype=np.float64)
    params = np.concatenate(([0., pre_val], t_src, v_src))
    return numeric(652, params, t_q, len(t_q))


def _causal_hold_to_48k(
    times_s: np.ndarray,
    values: np.ndarray,
    n_samples: int,
    sr: int = SR,
    *,
    pre_val: float = 0.0,
) -> np.ndarray:
    t = np.asarray(times_s, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if len(t) == 0 or len(v) == 0 or n_samples <= 0:
        return np.full(max(0, int(n_samples)), float(pre_val),
                       dtype=np.float64)
    _validate_hold(t, v)
    v_clean = np.where(np.isfinite(v), v, 0.0)
    params = np.concatenate(([sr, pre_val], t, v_clean))
    return numeric(652, params, (), n_samples)


def _validate_hold(t, v):
    if len(t) != len(v):
        raise ValueError(
            "Mismatched time/value lengths in _causal_hold_to_48k: "
            f"{len(t)} vs {len(v)}")
    if not np.all(np.isfinite(t)) or (
            len(t) > 1 and np.any(np.diff(t) < 0.0)):
        raise ValueError(
            "Timestamps in _causal_hold_to_48k must be finite and "
            "non-decreasing")


def _causal_one_pole_lp(x: np.ndarray, tau_s: float,
                        sr: int = SR) -> np.ndarray:
    if len(x) == 0 or tau_s <= 0.0:
        return x.copy()
    return numeric(653, (tau_s, sr, 0.), x, len(x))


def _causal_lp_from_init(x_48k: np.ndarray, tau_s: float,
                         init_val: float) -> np.ndarray:
    """Low-pass a channel that starts at a known initial value."""
    if len(x_48k) == 0 or tau_s <= 0.0:
        return x_48k.copy()
    return numeric(653, (tau_s, SR, init_val), x_48k, len(x_48k))


def _causal_stream_48k(times_s: np.ndarray, values: np.ndarray,
                       n_samples: int, tau_s: float) -> np.ndarray:
    """Zero-order hold to 48 kHz followed by a causal one-pole smoother."""
    held = _causal_hold_to_48k(times_s, values, n_samples)
    return _causal_one_pole_lp(held, tau_s)


def _mute_outside(stream: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Zero a stream wherever its contact gate is closed."""
    stream[~live] = 0.0
    return stream
