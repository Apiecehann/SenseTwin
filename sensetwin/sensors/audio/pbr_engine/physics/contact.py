"""Contact law: compliance, Hertz duration and work roots."""
from __future__ import annotations

import math
from ..core.constants import PI
from ..core.contact_law import (
    ContactLaw,
    _contact_radius,
    _hc_b_from_restitution,
    _restitution_from_hc_b,
    _solve_monotone_work_root,
    hertz_duration,
    reduced_modulus,
)


def is_shell_contact_model(model: str) -> bool:
    """Whether a neutral contact model describes a curved shell."""
    from .contact_models import SHELL_CONTACT_MODELS
    return model in SHELL_CONTACT_MODELS


def support_compliance(mat, face_indentation: bool, support_mat=None) -> float:
    """Series compliance of a body resting on a support surface.

    The body contributes its own contact modulus, transverse when its face
    indents, and the support contributes its bending-free indentation
    modulus when the scene states one.
    """
    own = (1 - mat.poisson**2) / (
        mat.contact_modulus_perp_pa if face_indentation
        else mat.contact_modulus_pa)
    if support_mat is None:
        return own
    return own + (1 - support_mat.poisson**2) / (
        support_mat.contact_modulus_perp_pa
        or support_mat.contact_modulus_pa)


def compute_two_body_contact_law(mat_a, mat_b, geom_a, geom_b, v_impact_m_s,
                                 m_eff_kg, contact_kd=None,
                                 local_flex_compliance_m_n=0.0, *,
                                 pair_contact_radius_m=None):
    """Hertz coefficient, HC velocity coefficient and contact duration."""
    v, m = v_impact_m_s, m_eff_kg
    _validate_law_inputs(m, v, local_flex_compliance_m_n, contact_kd)
    inverse = sum(_surface_compliance(mat, body)
                  for mat, body in ((mat_a, geom_a), (mat_b, geom_b)))
    e_star = 1 / inverse
    radius = _pair_radius(geom_a, geom_b, pair_contact_radius_m)
    k = 4 / 3 * e_star * math.sqrt(radius)
    tau = hertz_duration(m, radius, e_star, v)
    work = .5 * m * v * v
    # Match total indentation at the elastic energy turning point. Only linear
    # compliances (m/N) are added. E* remains the intrinsic surface-pair value.
    delta = (1.25 * m * v * v / k)**.4
    for geom, mat in ((geom_a, mat_a), (geom_b, mat_b)):
        delta, k, tau = _porous_law(geom, mat, delta, k, tau, work, radius)
    stiffness, tau = _series_law(k, tau, delta, work,
                                 local_flex_compliance_m_n)
    loss = max(mat_a.loss_factor_eta, mat_b.loss_factor_eta)
    damping_scale = math.sqrt(1 + max(0., contact_kd or 0.) * tau / m)
    restitution = math.exp(-.5 * PI * loss * damping_scale)
    diss_hc = _hc_b_from_restitution(restitution) / v
    return ContactLaw(stiffness, diss_hc, 1.5, e_star, tau)


def _validate_law_inputs(mass, speed, compliance, dashpot):
    if not all(math.isfinite(x) and x > 0 for x in (mass, speed)):
        raise ValueError(
            "Contact requires positive finite reduced mass and approach speed")
    _validate_compliance(compliance)
    _validate_dashpot(dashpot)


def _validate_compliance(compliance):
    if not math.isfinite(compliance) or compliance < 0:
        raise ValueError("Invalid series compliance")


def _validate_dashpot(dashpot):
    if dashpot is not None and not math.isfinite(dashpot):
        raise ValueError("Invalid contact dashpot")


def _surface_compliance(mat, body):
    modulus = (mat.contact_modulus_perp_pa if body.face_indentation
               else mat.contact_modulus_pa)
    return (1-mat.poisson**2)/modulus


def _pair_radius(geom_a, geom_b, stated):
    radius = (_contact_radius(geom_a, geom_b)
              if stated is None else stated)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Pair curvature radius must be positive and finite")
    return radius


def _porous_law(geom, mat, delta, k, tau, work, radius):
    if not (geom.is_static and geom.contact_model == "porous_layer"):
        return delta, k, tau
    # Thin-layer compression under a paraboloid adds a force B*delta^2.
    modulus = (mat.contact_modulus_pa * (1 - mat.poisson)
               / ((1 + mat.poisson) * (1 - 2 * mat.poisson)))
    base = PI * modulus * radius / geom.dims_m[2]
    delta = _solve_monotone_work_root(
        delta, work,
        lambda d, _k=k, _b=base: (
            .4 * _k * d**2.5 + _b * d**3 / 3.0,
            _k * d**1.5 + _b * d**2),
    )
    k_bonded = work / (.4 * delta**2.5)
    tau *= (k / k_bonded)**.4
    return delta, k_bonded, tau


def _series_law(k, tau, delta, work, compliance):
    if compliance <= 0.0:
        return k, tau
    # Exact series turning-point energy balance:
    # W = (2/5) k d^(5/2) + (1/2) C (k d^(3/2))^2.
    c_ser = float(compliance)
    d_hertz = _solve_monotone_work_root(
        delta, work,
        lambda d, _k=k, _c=c_ser: (
            .4 * _k * d**2.5 + .5 * _c * (_k**2) * d**3,
            _k * d**1.5 + 1.5 * _c * (_k**2) * d**2),
    )
    f_exact = k * (d_hertz ** 1.5)
    stiffness = (f_exact ** 2.5) / ((2.5 * work) ** 1.5)
    tau *= (k / stiffness)**.4
    return stiffness, tau
