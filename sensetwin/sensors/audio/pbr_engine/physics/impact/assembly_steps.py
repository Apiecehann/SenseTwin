"""Assemble each event contact law and its radiators."""
from __future__ import annotations
import math
from dataclasses import replace

from ...core.constants import PI
from ..contact import (
    _hc_b_from_restitution,
    _restitution_from_hc_b,
    compute_two_body_contact_law,
    is_shell_contact_model,
)
from .fields import _receptance, _surface_compliance, wall_compliance
from .radiation_steps import _event_radiation


def _event_law(state, radius, hardness):
    """Resolve the per-event contact law and indentation geometry."""
    m, v, point_a, kd, dynamic, law = _base_law(state, radius)
    dynamic, law = _strain_rate_law(state, dynamic, law, v, m, kd, radius)
    law, m, v = _punch_seat_law(state, dynamic, law, v, m, radius, kd)
    compliance = _contact_compliance(state, law, m, v, point_a)
    if compliance:
        law = compute_two_body_contact_law(
            *dynamic, state.geom_a, state.geom_b, v, m, kd, compliance,
            pair_contact_radius_m=radius)
    law, m = _match_duration(state, law, m)
    law, indentation, peak_force, patch = _plastic_law(
        state, dynamic, law, v, m, kd, radius, hardness, compliance)
    return law, m, v, dynamic, indentation, peak_force, patch


def _base_law(state, radius):
    """Resolve event mass, speed and the initial Hertz law."""
    incident, v = _work_kinematics(state)
    state.pulse_mass = state.pulse_masses[state.i]
    state.flexible = _flexible_port(state)
    m = incident if state.flexible else state.pulse_mass or incident
    point_a = state.points_a[state.i]
    kd = _event_damping(state)
    dynamic = (state.mat_a, state.mat_b)
    law = compute_two_body_contact_law(
        *dynamic, state.geom_a, state.geom_b, v, m, kd,
        pair_contact_radius_m=radius)
    return m, v, point_a, kd, dynamic, law


def _flexible_port(state):
    """An open shell struck locally flexes over the incident approach."""
    bodies = (state.geom_a, state.geom_b)
    if _both_shells(state):
        return False
    return any(is_shell_contact_model(geom.contact_model)
               and bank.mass_normalized_drives
               for geom, bank in zip(bodies, state.banks))


def _match_duration(state, law, mass):
    """Match the turning-point duration and compression impulse."""
    if not state.flexible or not state.pulse_mass:
        return law, mass
    stiffness = (law.k_hertz / mass) * state.pulse_mass
    return law._replace(k_hertz=stiffness), state.pulse_mass


def _work_kinematics(state):
    m, v, _, _ = state.ev_kin[state.i]
    if state.ev.measured_load is not None:
        # Geometry needs a speed even for a silent, zero-impulse row.
        return m, max(v, 1.e-6)
    return m, v


def _event_damping(state):
    if state.ev.contact_kd is None:
        return state.contact_kd
    return state.ev.contact_kd


def _strain_rate_law(state, dynamic, law, v, m, kd, radius):
    """Adjust elastomer indentation modulus to the strain rate."""
    if not _strain_rate_eligible(state, dynamic):
        return dynamic, law
    # A constant-loss viscoelastic solid has E'(f) proportional to
    # f^alpha, tan(pi*alpha/2)=eta. Treat the elastomer indentation
    # prior as a low-rate (1 Hz) modulus; keep radiating-body moduli.
    for _ in range(3):
        hz = max(1., .5/law.tau_c_s)
        dynamic = _rate_materials(state, hz)
        law = compute_two_body_contact_law(
            *dynamic, state.geom_a, state.geom_b, v, m, kd,
            pair_contact_radius_m=radius)
    return dynamic, law


def _strain_rate_eligible(state, dynamic):
    porous = any(g.contact_model == "porous_layer"
                 for g in (state.geom_a, state.geom_b))
    elastomer = any(mat.category == "elastomer" for mat in dynamic)
    return state.resolved and not porous and elastomer


def _rate_materials(state, hz):
    return tuple(
        _rate_material(mat, hz) for mat in (state.mat_a, state.mat_b))


def _rate_material(mat, hz):
    if mat.category != "elastomer":
        return mat
    scale = hz**(2*math.atan(mat.loss_factor_eta)/PI)
    return replace(mat, contact_modulus_pa=mat.contact_modulus_pa*scale)


def _punch_seat_law(state, dynamic, law, v, m, radius, kd):
    """Seat an axial flat-ended punch on a plate and bound its rebound mass."""
    geom_a, geom_b = state.geom_a, state.geom_b
    punch = (geom_a.contact_model == "cylinder"
             and geom_b.contact_model == "plate")
    if not (state.resolved and punch):
        return law, m, v
    # An axial flat-ended punch progressively seats on the face.
    # Roughness restricts the engaged fraction of the punch radius.
    # Match its linear indentation work with the native Hertz law
    # at maximum compression, preserving measured event work.
    def punch_law(mass, speed):
        hertz = compute_two_body_contact_law(
            *dynamic, geom_a, geom_b, speed, mass, kd,
            pair_contact_radius_m=radius)
        indentation = (1.25*mass*speed**2/hertz.k_hertz)**.4
        face = geom_a.dims_m[0]*indentation/(indentation+state.roughness)
        punch_k = 2*hertz.e_star_pa*face
        punch_travel = speed*math.sqrt(mass/punch_k)
        equivalent = max(hertz.k_hertz,1.25*mass*speed**2/punch_travel**2.5)
        duration = hertz.tau_c_s * (hertz.k_hertz / equivalent)**.4
        return hertz._replace(k_hertz=equivalent, tau_c_s=duration)

    # The pad's own modes carry the slab's recoil once it is a group member,
    # so the contact keeps the incident reduced mass instead of pre-shrinking
    # it from a coupled Ritz bank.
    law = punch_law(m, v)
    return law, m, v


def _body_compliance(state, side, geom, mat, point, tau):
    """The series compliance of one body's struck surface.

    An independent point port already answers through the pulse inertia.
    """
    drive = state.contact_drives[side]
    if drive is not None:
        if state.pulse_mass is not None and not state.flexible:
            return 0.
        return _receptance(state.banks[side].frequency_hz, drive[state.i],
                           tau)
    return _surface_compliance(mat, geom, point, tau, state.resolved)


def _contact_compliance(state, law, m, v, point_a):
    """Resolve surface and shell series compliance for this event."""
    if _both_shells(state):
        return _shell_compliance(state, law, m, v)
    return (
        _body_compliance(state, 0, state.geom_a, state.mat_a, point_a,
                         law.tau_c_s)
        + _body_compliance(state, 1, state.geom_b, state.mat_b,
                           state.ev.point_b, law.tau_c_s))


def _both_shells(state):
    return all(is_shell_contact_model(g.contact_model)
               for g in (state.geom_a, state.geom_b))


def _shell_compliance(state, law, m, v):
    # Local bending precedes any additional travel from yielding.
    force = law.k_hertz**.4*(1.25*m*v*v)**.6
    compliance = 0.
    for shell, stock in ((state.geom_a, state.mat_a),
                         (state.geom_b, state.mat_b)):
        compliance += wall_compliance(shell, stock, 2*PI/law.tau_c_s)
        compliance += _shell_yield_compliance(shell, stock, force)
    return compliance


def _shell_yield_compliance(shell, stock, force):
    r, _, gauge = shell.dims_m
    bending_k = (8*stock.youngs_pa*gauge**2
                 / (r*math.sqrt(12*(1-stock.poisson**2))))
    # Average the yielded annular area over the growing indentation.
    yield_fraction = max(0., 1-(bending_k*gauge/force)**2)
    return yield_fraction/bending_k


def _plastic_law(state, dynamic, law, v, m, kd, radius, hardness, compliance):
    """Apply gross plastic flow and its restitution recoil."""
    # Hertz trial pressure compared with mean indentation hardness at
    # gross plastic flow. Above onset the rebounding elastic contact
    # carries a smaller fraction of the work into coherent vibration.
    indentation, force, patch, pressure = _trial_contact(law, v, m, radius)
    if pressure <= hardness:
        return law, indentation, force, patch
    return _plastic_contact(state, dynamic, law, v, m, kd, radius, hardness,
                            compliance, patch, pressure)


def _trial_contact(law, v, m, radius):
    indentation = (1.25*m*v*v/law.k_hertz)**.4
    force = law.k_hertz*indentation**1.5
    patch = (3*force*radius/(4*law.e_star_pa))**(1/3)
    return indentation, force, patch, force/(PI*patch**2)


def _plastic_contact(state, dynamic, law, v, m, kd, radius, hardness,
                     compliance, patch, pressure):
    # A fully plastic impression supports F = H*pi*R*delta.
    # Its additional local travel is in series with any panel flex.
    travel = patch**2/radius*(pressure/hardness-1.)
    force = law.k_hertz*((1.25*m*v*v/law.k_hertz)**.4)**1.5
    law = compute_two_body_contact_law(
        *dynamic, state.geom_a, state.geom_b, v, m, kd,
        compliance + travel/force, pair_contact_radius_m=radius)
    recoil = (hardness/pressure)**.625
    restitution = _restitution_from_hc_b(law.diss_hc * v)
    law = law._replace(
        diss_hc=_hc_b_from_restitution(restitution * recoil) / v)
    # Restitution already carries the loss at a reciprocal port.
    if state.pulse_mass is None:
        _scale_plastic_drive(state, recoil)
    # Derive post-plastic force and footprint from final constitutive state.
    indentation = (1.25*m*v*v/law.k_hertz)**.4
    force = law.k_hertz*indentation**1.5
    return law, indentation, force, math.sqrt(force/(PI*hardness))


def _scale_plastic_drive(state, recoil):
    if state.ev.measured_load is not None:
        return
    if not state.scale_bank_pickups:
        state.drive_scale *= recoil
        return
    _scale_banks(state, recoil)


def _scale_banks(state, recoil):
    for bank in state.banks:
        bank.per_event_pickup_gains[state.i] *= recoil
