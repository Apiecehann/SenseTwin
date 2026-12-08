"""State stepping and residual pulse kernels."""
from __future__ import annotations

import math
import numpy as np
from ...layer2_principled import C_AIR
from scipy.linalg import expm


def _state_step(stiffness, damping, drive, sr):
    """Exact zero-order-hold propagator, including forcing in N."""
    n, ports = drive.shape
    system = np.zeros((2 * n + ports, 2 * n + ports))
    system[:n, n:2 * n] = np.eye(n)
    system[n:2 * n, :n] = -stiffness
    system[n:2 * n, n:2 * n] = -damping
    system[n:2 * n, 2 * n:] = drive
    step = expm(system / sr)
    return step[:2 * n, :2 * n], step[:2 * n, 2 * n:]

def _tukey_antiderivative(u: np.ndarray, alpha: float) -> np.ndarray:
    """Exact antiderivative W(u) = int_0^u w(s) ds of unit-height symmetric Tukey window."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    if alpha <= 1.0e-12:
        return u.copy()
    r = 0.5 * min(1.0, float(alpha))
    out = np.empty_like(u)
    m1 = u < r
    m3 = u > (1.0 - r)
    m2 = (~m1) & (~m3)
    # Rise: w(s) = 0.5 * (1 - cos(pi*s/r)) -> int = 0.5 * (s - (r/pi) * sin(pi*s/r))
    if np.any(m1):
        s = u[m1]
        out[m1] = 0.5 * (s - (r / math.pi) * np.sin(math.pi * s / r))
    # Plateau: w(s) = 1 -> int = 0.5*r + (s - r) = s - 0.5*r
    if np.any(m2):
        out[m2] = u[m2] - 0.5 * r
    # Fall: w(s) = 0.5 * (1 - cos(pi*(1-s)/r)) -> int from (1-r) to s is
    #       0.5*(s - (1-r)) + 0.5*(r/pi)*sin(pi*(1-s)/r)
    if np.any(m3):
        s = u[m3]
        out[m3] = (1.0 - 1.5 * r) + 0.5 * (s - (1.0 - r) + (r / math.pi) * np.sin(math.pi * (1.0 - s) / r))
    return out

def _reconstruct_residual_pulse(extra_impulse: float, width_s: float, peak_force_n: float, sr: float) -> np.ndarray:
    """Reconstruct a smooth non-negative residual force pulse conserving impulse and honoring peak_force_n."""
    if extra_impulse <= 0.0 or width_s <= 0.0:
        return np.zeros(0, dtype=float)
    size = max(1, int(math.ceil(width_s * sr)))
    edges = np.minimum(np.arange(size + 1, dtype=float) / (width_s * sr), 1.0)
    # For a raised-cosine pulse (alpha=1), continuous peak is 2 * J / W.
    # For a Tukey pulse of taper fraction alpha in [0, 1], continuous peak is J / (W * (1 - alpha/2)).
    f_mean = extra_impulse / width_s
    if peak_force_n > 0.0 and peak_force_n < 2.0 * f_mean:
        alpha = float(np.clip(2.0 * (1.0 - f_mean / peak_force_n), 0.0, 1.0))
    else:
        alpha = 1.0
    w_int = _tukey_antiderivative(edges, alpha)
    w_tot = float(w_int[-1])
    if w_tot <= 0.0:
        return np.zeros(0, dtype=float)
    return sr * extra_impulse * np.diff(w_int) / w_tot

def _disk_delay_kernel(engaged_radius_m: float, sr: float) -> np.ndarray:
    """Analytical retarded-time semicircular projection kernel of a circular disk."""
    width = 2.0 * engaged_radius_m * math.sqrt(2.0 / 3.0) * sr / C_AIR
    if width <= 1.0e-9:
        return np.ones(1, dtype=float)
    u = np.clip(2.0 * np.arange(math.ceil(width) + 1) / width - 1.0, -1.0, 1.0)
    return np.diff(np.arcsin(u) + u * np.sqrt(1.0 - u * u)) / math.pi
