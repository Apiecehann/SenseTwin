"""Contact-law primitives shared by extraction, granular scheduling and physics."""
from __future__ import annotations

import math
from typing import NamedTuple

from .constants import PI


class ContactLaw(NamedTuple):
    k_hertz: float
    diss_hc: float
    shape_alpha: float
    e_star_pa: float
    tau_c_s: float


def reduced_modulus(mat_a, mat_b):
    return 1.0 / sum((1.0 - m.poisson**2) / m.contact_modulus_pa
                     for m in (mat_a, mat_b))


def _contact_radius(a, b):
    curvature = 1 / a.curvature_m + 1 / b.curvature_m
    return 1 / curvature if curvature else min(a.radius_m, b.radius_m)


def hertz_duration(mass, curvature_radius, modulus, normal_speed):
    """Elastic contact time for the reduced mass and curvature, in seconds."""
    if not all(math.isfinite(x) and x > 0
               for x in (mass, curvature_radius, modulus)):
        raise ValueError(
            "hertz_duration requires positive finite mass, radius and modulus")
    if not math.isfinite(normal_speed) or normal_speed < 0:
        raise ValueError(
            "hertz_duration requires finite non-negative normal speed")
    if normal_speed == 0.0:
        return math.inf
    return 2.87 * (mass**2 / (curvature_radius * modulus**2 * normal_speed))**.2


def _hc_b_from_restitution(restitution: float) -> float:
    """Solve -b*e - ln(1 - b*e) = b - ln(1 + b) for b = diss_hc * v."""
    e = min(max(float(restitution), 1.0e-4), 1.0)
    if e >= 1.0 - 1.0e-12:
        return 0.0
    lo = 0.0
    hi = (1.0 - 1.0e-12) / e
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        u = mid * e
        val = (-u - math.log1p(-u)) - (mid - math.log1p(mid))
        if val < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def _restitution_from_hc_b(b: float) -> float:
    """Invert e(b) from b = diss_hc * v >= 0."""
    b = max(0.0, float(b))
    if b <= 1.0e-12:
        return 1.0
    rhs = b - math.log1p(b)
    lo = 0.0
    hi = 1.0 - 1.0e-15
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = -mid - math.log1p(-mid)
        if val < rhs:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-12:
            break
    return min(1.0, max(0.0, 0.5 * (lo + hi) / b))


def _solve_monotone_work_root(delta_hi: float, work: float, eval_fn) -> float:
    """Safeguarded Newton-bisection for a strictly increasing work root."""
    lo = 0.0
    hi = float(delta_hi)
    d = 0.5 * hi
    for _ in range(60):
        val, deriv = eval_fn(d)
        err = val - work
        if abs(err) <= 1.0e-12 * work or hi - lo <= 1.0e-14 * max(hi, 1.0e-30):
            break
        if err < 0.0:
            lo = d
        else:
            hi = d
        cand = d - err / deriv if deriv > 0.0 else 0.5 * (lo + hi)
        if lo < cand < hi:
            d = cand
        else:
            d = 0.5 * (lo + hi)
    return d
