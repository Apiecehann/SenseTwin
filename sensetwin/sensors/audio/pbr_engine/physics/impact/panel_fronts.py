"""Early outgoing bending-wave pressure bands for panel-like bodies."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import C_AIR, PI, RECEIVER_DISTANCE_M, RHO_AIR
from ..contact import is_shell_contact_model
from ..modal.plate import _plate_scale, _wood_axes


def _front_eligible(state, g, other):
    return (state.resolved
            and g.contact_model in {"plate", "box", "bowl"}
            and not is_shell_contact_model(other.contact_model))


def _front_geometry(mat, g):
    h = g.wall_thickness_m or g.dims_m[2]
    span = _front_span(g)
    if h >= span/4:
        return None
    return h, span, _front_areal_mass(mat, g, h)


def _front_span(g):
    if is_shell_contact_model(g.contact_model):
        return 2*g.radius_m
    return min(g.dims_m[:2])


def _front_areal_mass(mat, g, h):
    if g.support_boundary == "rail_supported":
        return g.mass_kg/g.area_m2
    return mat.density_kg_m3*h


def _front_pressure(g, law, h, areal_mass, beta, peak_force, v):
    transmission = 8*areal_mass*beta/(8*areal_mass*beta + peak_force/v)
    pressure = (1.24846*RHO_AIR*transmission
                / (8*areal_mass*RECEIVER_DISTANCE_M))
    if is_shell_contact_model(g.contact_model):
        return _shell_front_pressure(g, pressure, depth=g.dims_m[1])
    return pressure*_plate_front_factor(g, law, h)


def _shell_front_pressure(g, pressure, depth):
    r, _, _ = g.dims_m
    return pressure*math.sin(2*math.atan(depth/r))


def _plate_front_factor(g, law, h):
    if g.contact_model != "plate":
        return 1.
    if g.is_static:
        return min(1., 2*PI*h/(C_AIR*law.tau_c_s))
    return 1/math.sqrt(3)  # angle-averaged free-panel dipole


def _panel_band(beta, span, h, patch):
    low = beta*(PI/span)**2/(2*PI)
    footprint = max(patch, h)
    high = min(beta/(2*PI*footprint**2), C_AIR/(2*footprint))
    return low, min(high, C_AIR/span)


def _rail_supported_front(mat, g, d11, et, h, areal_mass, ex,
                          pressure, tau, patch):
    """The L-propagating front towards a rail-supported slab's bearings."""
    _, shear = _wood_axes(mat)
    theta = (np.arange(32)+.5)*PI/64
    cx, sy = np.cos(theta)**2, np.sin(theta)**2
    cross = mat.poisson*et+2*shear.lt*(1-mat.poisson**2*et)
    rigidity = d11*(cx**2+2*cross*cx*sy+et*sy**2)
    beta = 1/np.mean(np.sqrt(areal_mass/rigidity))
    # The front travels along L towards the rails; its transverse motion is
    # along T, so its Mindlin shear reference is G_LT alone.
    cs = math.sqrt((5/6)*ex*h*shear.lt/areal_mass)
    span = min(g.dims_m[:2])
    footprint = max(patch, h)
    low = beta*(PI/span)**2/(2*PI)
    high = min(
        beta/(2*PI*footprint**2*math.hypot(1., beta/(cs*footprint))),
        C_AIR/(2*footprint),
    )
    aperture = min(span, 2*math.sqrt(beta*tau))
    high = min(high, C_AIR/aperture)
    if high > low:
        return ((float(pressure), float(low), float(high)),)
    return None


def _front_bands(mat, g, law, v, peak_force, patch, h, span, areal_mass):
    # Early outgoing bending wave. The first J0 lobe sweeps
    # 2*pi*j01*J1(j01)/k_b^2 of surface, k_b^2 = omega/beta.
    # Rayleigh pressure rho_air*dU/dt/(2*pi*r), divided by the
    # point impedance 8*rho*h*beta, gives Pa/N at one metre.
    beta = _plate_scale(mat, h)
    pressure = _front_pressure(
        g, law, h, areal_mass, beta, peak_force, v,
    )
    if g.support_boundary == "rail_supported":
        axes, _ = _wood_axes(mat)
        et = axes[2]
        ex = g.flexural_modulus_pa or mat.youngs_pa
        d11 = ex*h**3/(12*(1-mat.poisson**2*et))
        return _rail_supported_front(
            mat, g, d11, et, h, areal_mass, ex, pressure, law.tau_c_s, patch,
        )
    low, high = _panel_band(beta, span, h, patch)
    if high > low:
        return ((pressure, low, high),)
    return None


def _bending_front(state, mat, g, other, law, v, peak_force, patch):
    """Early outgoing bending-wave pressure band for a panel-like body."""
    if not _front_eligible(state, g, other):
        return None
    geometry = _front_geometry(mat, g)
    if geometry is None:
        return None
    h, span, areal_mass = geometry
    return _front_bands(
        mat, g, law, v, peak_force, patch, h, span, areal_mass,
    )
