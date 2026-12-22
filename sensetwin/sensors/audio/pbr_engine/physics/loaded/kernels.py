"""State stepping and residual pulse kernels."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import C_AIR
from ...core.numeric import numeric


def _state_step(stiffness, damping, drive, sr):
    """Exact zero-order-hold propagator, including forcing in N."""
    n, ports = drive.shape
    system = np.zeros((2 * n + ports, 2 * n + ports))
    system[:n, n:2 * n] = np.eye(n)
    system[n:2 * n, :n] = -stiffness
    system[n:2 * n, n:2 * n] = -damping
    system[n:2 * n, 2 * n:] = drive
    raw = numeric(740, [len(system), n, sr], system, system.size)
    step = raw.reshape(system.shape)
    return step[:2 * n, :2 * n], step[:2 * n, 2 * n:]


def _tukey_antiderivative(u: np.ndarray, alpha: float) -> np.ndarray:
    """Integrate the unit-height symmetric Tukey window up to u."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    if alpha <= 1.0e-12:
        return u.copy()
    r = 0.5 * min(1.0, float(alpha))
    out = np.empty_like(u)
    m1 = u < r
    m3 = u > (1.0 - r)
    m2 = (~m1) & (~m3)
    s = u[m1]
    out[m1] = 0.5 * (s - (r / math.pi) * np.sin(math.pi * s / r))
    out[m2] = u[m2] - 0.5 * r
    s = u[m3]
    tail = (r / math.pi) * np.sin(math.pi * (1.0 - s) / r)
    out[m3] = (1.0 - 1.5 * r) + 0.5 * (s - (1.0 - r) + tail)
    return out


def _taper(f_mean, peak_force_n):
    if 0.0 < peak_force_n < 2.0 * f_mean:
        return float(np.clip(2.0 * (1.0 - f_mean / peak_force_n), 0.0, 1.0))
    return 1.0


def _reconstruct_residual_pulse(
    extra_impulse: float, width_s: float, peak_force_n: float, sr: float
) -> np.ndarray:
    """Conserve residual impulse and honor the measured peak."""
    if min(extra_impulse, width_s) <= 0.0:
        return np.zeros(0, dtype=float)
    size = max(1, int(math.ceil(width_s * sr)))
    edges = np.minimum(np.arange(size + 1, dtype=float) / (width_s * sr), 1.0)
    # For a raised-cosine pulse (alpha=1), continuous peak is 2 * J / W.
    alpha = _taper(extra_impulse / width_s, peak_force_n)
    w_int = _tukey_antiderivative(edges, alpha)
    w_tot = float(w_int[-1])
    if w_tot <= 0.0:
        return np.zeros(0, dtype=float)
    return sr * extra_impulse * np.diff(w_int) / w_tot


def _disk_delay_kernel(engaged_radius_m: float, sr: float) -> np.ndarray:
    """Project the circular disk onto retarded time."""
    width = 2.0 * engaged_radius_m * math.sqrt(2.0 / 3.0) * sr / C_AIR
    if width <= 1.0e-9:
        return np.ones(1, dtype=float)
    u = np.clip(2.0 * np.arange(math.ceil(width) + 1) / width - 1.0, -1.0, 1.0)
    return np.diff(np.arcsin(u) + u * np.sqrt(1.0 - u * u)) / math.pi
