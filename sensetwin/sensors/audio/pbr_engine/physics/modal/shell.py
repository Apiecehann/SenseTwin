"""Shell modes and the shear patch."""
from __future__ import annotations

from functools import lru_cache
import math
import numpy as np
from ...core.constants import PI
from ..bodies import _body_material
from ..contact import reduced_modulus
from .plate import (
    _block_frequencies,
    _lid_modal_mass,
    _loaded_cushion_modes,
    _plate_area_mean,
    _plate_f,
    _plate_is_clamped,
    _plate_modal_mass,
    _plate_phi,
    _plate_scale,
    _sealed_lid_modes,
    _table_modes,
    _wood_axes,
    cantilever_bank,
    plate_work_fraction,
)

def _support_prior(support):
    """The material an element rests on, stated as a body or as itself."""
    if support is None:
        return None
    if isinstance(support, str):
        from ...material.si.catalog import resolve_si_material

        return resolve_si_material(support)
    return _body_material(support)


def _free_cap_normal(r, h):
    cos_lip = math.cos(2*math.atan(h/r))
    return (1-cos_lip)*(2+cos_lip)/3


def _cap_foot_modulus(mat, support):
    if support:
        return reduced_modulus(mat, _support_prior(support))
    return mat.contact_modulus_pa/(1-mat.poisson**2)


def _resting_cap(mat, geom, support, r, h, n, ring, ring_mass):
    # The resting base imposes a displacement node on a spherical cap.
    cap_radius = (r*r+h*h)/(2*h)
    lip_angle = 2*math.atan(h/r)
    arc = cap_radius*lip_angle
    ks = PI/(2*arc)
    angles = (np.arange(16)+.5)*lip_angle/16
    envelope_sq = np.sin(ks*cap_radius*angles)**2
    ring_mass *= np.average(envelope_sq, weights=np.sin(angles))
    normal = (lip_angle/math.sin(lip_angle)**2
              * np.mean(np.sin(angles)**3*envelope_sq))
    membrane = (mat.wave_speed_m_s/(2*PI*cap_radius)
                * ks**2/(ks**2+(n/r)**2))
    if geom.support_boundary != "edge_clamped":
        indentation = (8*mat.youngs_pa*geom.dims_m[2]**2
                       / (cap_radius*math.sqrt(
                           12*(1-mat.poisson**2))))
        modulus = _cap_foot_modulus(mat, support)
        hertz = 4/3*modulus*math.sqrt(cap_radius)
        foot_k = 1.5*(hertz**2*geom.mass_kg*9.81)**(1/3)
        modal_k = ring_mass*(2*PI*membrane)**2
        membrane /= np.sqrt(1+modal_k*(1/indentation+1/foot_k))
    return np.hypot(ring, membrane), ring_mass, normal


def shell_orders(radius, height, gauge, poisson):
    from .convergence import spectral

    def trial(count):
        n = np.arange(2, count + 2)
        bend = gauge / radius / math.sqrt(12 * (1 - poisson**2))
        azimuth = bend * n * (n**2 - 1) / np.sqrt(n**2 + 1)
        axial = (PI * radius / height)**2
        wave = np.hypot(bend * (axial + n**2), axial / (axial + n**2))
        frequency = np.r_[azimuth, wave]
        return n, frequency, np.repeat(np.eye(2), count, axis=0)

    return spectral(trial)


def _shell_modes(mat, geom, support):
    r, h, gauge = geom.dims_m
    n = shell_orders(r, h, gauge, mat.poisson)
    flex = _plate_scale(mat, gauge)/(2*PI*r*r)
    ring = flex*n*(n*n-1)/np.sqrt(n*n+1)
    ring_mass = geom.mass_kg/2
    normal_area_ratio = 1.0
    if geom.shape == "thin_bowl_shell":
        if geom.support_boundary == "free":
            normal_area_ratio = _free_cap_normal(r, h)
        else:
            ring, ring_mass, normal_area_ratio = _resting_cap(
                mat, geom, support, r, h, n, ring, ring_mass)
    axial = PI*r/h
    membrane = mat.wave_speed_m_s/(2*PI*r) * axial**2/(axial**2+n*n)
    axial_family = np.hypot(flex*(axial**2+n*n), membrane)
    return ring, axial_family, ring_mass, normal_area_ratio

def shell_lobe(order: int, axial: bool, height: float, points):
    """Circumferential lobe with an optional axial half-wave."""
    theta = np.arctan2(points[:, 1], points[:, 0])
    values = np.cos(order * theta)
    if axial:
        z = np.clip(points[:, 2] / height, 0.0, 1.0)
        values = values * np.sin(PI * z)
    return values


def cap_lobe(order: int, axial: bool, radius: float, height: float, points):
    """Spherical-cap lobe: the polar taper times the circumferential ring.

    The apex is a single point where every azimuth meets, so a ring of
    order ``n`` carries ``sin(theta)**n`` and vanishes there; a breathing
    mode (``n=0``) is uniform.
    """
    cap = (radius ** 2 + height ** 2) / (2.0 * height)
    z = np.clip(points[:, 2], 0.0, height)
    cos_polar = np.clip(1.0 - z / cap, -1.0, 1.0)
    sin_polar = np.sqrt(np.maximum(0.0, 1.0 - cos_polar ** 2))
    theta = np.arctan2(points[:, 1], points[:, 0])
    values = sin_polar ** order * np.cos(order * theta)
    if axial:
        values = values * np.sin(PI * z / height)
    return values


def _cap_shape_square(order, axial, phi, cap, height):
    z = cap*(1.0-np.cos(phi))
    shape = np.sin(phi)**order
    if axial:
        shape = shape*np.sin(PI*z/height)
    return shape**2


@lru_cache(maxsize=128)
def cap_mean_square(order: int, axial: bool, radius: float,
                    height: float) -> float:
    """Spherical-area mean square of one cap lobe, with azimuthal average."""
    if order == 0 and not axial:
        return 1.0
    cap = (radius**2+height**2)/(2.0*height)
    lip = 2.0*math.atan(height/radius)
    nodes, weights = np.polynomial.legendre.leggauss(64)
    phi = (nodes+1.0)*lip/2.0
    square = _cap_shape_square(order, axial, phi, cap, height)
    measure = weights*(lip/2.0)*np.sin(phi)
    angular = 1.0 if order == 0 else 0.5
    return float(angular*np.sum(square*measure)/(1.0-math.cos(lip)))


def _shear_patch(geom, load):
    # Saint-Venant decay limits the mobilized depth of thick stock to one
    # load radius. Thin facings instead mobilize their entire thickness.
    depth = min(geom.dims_m[2], load.radius_m)
    radius = load.radius_m + depth
    span = min(max(geom.dims_m[:2]), 2*radius)
    return depth, span, min(geom.area_m2, PI*radius**2)
