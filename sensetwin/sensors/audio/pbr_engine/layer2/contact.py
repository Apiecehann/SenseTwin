"""Contact for the layer2 physics package."""
from __future__ import annotations

from .common import *  # noqa: F401,F403

class ContactLaw(NamedTuple):
    k_hertz: float
    diss_hc: float
    shape_alpha: float
    e_star_pa: float
    tau_c_s: float

def reduced_modulus(mat_a, mat_b):
    return 1.0 / sum((1.0-m.poisson**2)/m.contact_modulus_pa for m in (mat_a, mat_b))

def _contact_radius(a, b):
    curvature = 1/a.curvature_m + 1/b.curvature_m
    return 1/curvature if curvature else min(a.radius_m, b.radius_m)

def hertz_duration(mass, curvature_radius, modulus, normal_speed):
    """Elastic contact time for the reduced mass and curvature, in seconds."""
    if not all(math.isfinite(x) and x > 0 for x in (mass, curvature_radius, modulus)):
        raise ValueError("hertz_duration requires positive finite mass, radius and modulus")
    if not math.isfinite(normal_speed) or normal_speed < 0:
        raise ValueError("hertz_duration requires finite non-negative normal speed")
    if normal_speed == 0.0:
        return math.inf
    return 2.87*(mass**2/(curvature_radius*modulus**2*normal_speed))**.2

def _hc_b_from_restitution(restitution: float) -> float:
    """Solve exact Hunt-Crossley restitution relation -b*e - ln(1 - b*e) = b - ln(1 + b) for b = diss_hc * v."""
    e = min(max(float(restitution), 1.0e-4), 1.0)
    if e >= 1.0 - 1.0e-12:
        return 0.0
    # Monotonic root strictly inside (0, 1/e): h(b) = -b*e - ln(1-b*e) - (b - ln(1+b)).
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
    """Invert exact Hunt-Crossley restitution e(b) from b = diss_hc * v >= 0."""
    b = max(0.0, float(b))
    if b <= 1.0e-12:
        return 1.0
    rhs = b - math.log1p(b)
    # Solve -u - ln(1 - u) = rhs for u = b*e in (0, 1).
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
    """Safeguarded Newton-bisection for strictly increasing f(d) - work = 0 on (0, delta_hi]."""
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

def compute_two_body_contact_law(mat_a, mat_b, geom_a, geom_b, v_impact_m_s,
                                 m_eff_kg, contact_kd=None, local_flex_compliance_m_n=0.0, *, pair_contact_radius_m=None):
    """Hertz coefficient in N/m^1.5, HC velocity coefficient in s/m, contact duration in s."""
    v, m = v_impact_m_s, m_eff_kg
    if not all(math.isfinite(x) and x > 0 for x in (m, v)):
        raise ValueError("Contact requires positive finite reduced mass and approach speed")
    if not math.isfinite(local_flex_compliance_m_n) or local_flex_compliance_m_n < 0:
        raise ValueError("Invalid series compliance")
    if contact_kd is not None and not math.isfinite(contact_kd):
        raise ValueError("Invalid contact dashpot")
    inverse = sum((1-mat.poisson**2)/(mat.contact_modulus_perp_pa if body.face_indentation else mat.contact_modulus_pa)
                  for mat, body in ((mat_a, geom_a), (mat_b, geom_b)))
    e_star = 1/inverse
    radius = _contact_radius(geom_a, geom_b) if pair_contact_radius_m is None else pair_contact_radius_m
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Pair curvature radius must be positive and finite")
    k = 4/3 * e_star * math.sqrt(radius)
    tau = hertz_duration(m,radius,e_star,v)
    work = .5*m*v*v
    # Match total indentation at the elastic energy turning point. Only linear
    # compliances (m/N) are added. E* remains the intrinsic surface-pair value.
    delta = (1.25*m*v*v/k)**.4
    for geom, mat in ((geom_a, mat_a), (geom_b, mat_b)):
        if geom.is_static and geom.shape == "porous_mat":
            # Thin-layer compression under a paraboloid adds a force B*delta^2.
            # Bracket positive root on (0, delta_H] and converge to relative work tolerance.
            modulus = mat.contact_modulus_pa*(1-mat.poisson)/((1+mat.poisson)*(1-2*mat.poisson))
            base = PI*modulus*radius/geom.dims_m[2]
            delta = _solve_monotone_work_root(
                delta, work,
                lambda d, _k=k, _b=base: (.4*_k*d**2.5 + _b*d**3/3.0, _k*d**1.5 + _b*d**2),
            )
            k_bonded = work/(.4*delta**2.5)
            tau *= (k/k_bonded)**.4
            k = k_bonded
    if local_flex_compliance_m_n > 0.0:
        # Exact series turning-point energy balance: W = (2/5) k d^(5/2) + (1/2) C (k d^(3/2))^2.
        # Fit the equivalent Hertz law to the exact turning-point peak force F_peak = k * d^(3/2)
        # at energy W so linear-compliance-dominated shell/lid impacts never overshoot peak force.
        c_ser = float(local_flex_compliance_m_n)
        d_hertz = _solve_monotone_work_root(
            delta, work,
            lambda d, _k=k, _c=c_ser: (.4*_k*d**2.5 + .5*_c*(_k**2)*d**3, _k*d**1.5 + 1.5*_c*(_k**2)*d**2),
        )
        f_exact = k * (d_hertz ** 1.5)
        stiffness = (f_exact ** 2.5) / ((2.5 * work) ** 1.5)
        tau *= (k/stiffness)**.4
    else:
        stiffness = k
    loss = max(mat_a.loss_factor_eta, mat_b.loss_factor_eta)
    damping_scale = math.sqrt(1 + max(0., contact_kd or 0.) * tau / m)
    restitution = math.exp(-.5*PI*loss*damping_scale)
    diss_hc = _hc_b_from_restitution(restitution) / v
    return ContactLaw(stiffness, diss_hc, 1.5, e_star, tau)
