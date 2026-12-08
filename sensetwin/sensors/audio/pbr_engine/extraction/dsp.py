"""Causal resampling and smoothing helpers."""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import lfilter

from ..core.constants import SR


def _causal_zoh_at(
    t_src: np.ndarray,
    v_src: np.ndarray,
    t_q: np.ndarray,
    pre_val: float = 0.0,
) -> np.ndarray:
    if len(t_src) == 0 or len(t_q) == 0:
        return np.full(len(t_q), float(pre_val), dtype=np.float64)
    idx = np.searchsorted(t_src, t_q, side="right") - 1
    out = v_src[np.clip(idx, 0, len(v_src) - 1)].astype(
        np.float64, copy=True)
    out[idx < 0] = float(pre_val)
    return out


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
    if len(t) != len(v):
        raise ValueError(
            "Mismatched time/value lengths in _causal_hold_to_48k: "
            f"{len(t)} vs {len(v)}")
    if not np.all(np.isfinite(t)) or (
            len(t) > 1 and np.any(np.diff(t) < 0.0)):
        raise ValueError(
            "Timestamps in _causal_hold_to_48k must be finite and "
            "non-decreasing")
    v_clean = np.where(np.isfinite(v), v, 0.0)
    q = np.arange(n_samples, dtype=np.float64) / float(sr)
    idx = np.searchsorted(t, q, side="right") - 1
    out = v_clean[np.clip(idx, 0, len(v_clean) - 1)].astype(
        np.float64, copy=True)
    out[idx < 0] = float(pre_val)
    return out


def _causal_one_pole_lp(x: np.ndarray, tau_s: float,
                        sr: int = SR) -> np.ndarray:
    if len(x) == 0 or tau_s <= 0.0:
        return x.copy()
    alpha = 1.0 - math.exp(-1.0 / max(tau_s * sr, 1.0))
    return lfilter([alpha], [1.0, -(1.0 - alpha)], x)


def _causal_lp_from_init(x_48k: np.ndarray, tau_s: float,
                         init_val: float) -> np.ndarray:
    """Low-pass a channel that starts at a known initial value."""
    if len(x_48k) == 0 or tau_s <= 0.0:
        return x_48k.copy()
    return init_val + _causal_one_pole_lp(x_48k - init_val, tau_s)


def _causal_stream_48k(times_s: np.ndarray, values: np.ndarray,
                       n_samples: int, tau_s: float) -> np.ndarray:
    """Zero-order hold to 48 kHz followed by a causal one-pole smoother."""
    held = _causal_hold_to_48k(times_s, values, n_samples)
    return _causal_one_pole_lp(held, tau_s)


def _mute_outside(stream: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Zero a stream wherever its contact gate is closed."""
    stream[~live] = 0.0
    return stream
