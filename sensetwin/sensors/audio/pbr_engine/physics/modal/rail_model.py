"""Coupled Ritz model of a free-edged orthotropic slab on translating rail lines."""
from __future__ import annotations
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import PI
from ..bank import ModalBank
from dataclasses import replace
from .plate import _wood_axes
from .quadrature import weighted_inner
from .rail_coupling import _rail_supports
from .rail_radiation import _rail_damp, _rail_radiate


def _rail_resonator(mat, geom, points, table, contact_load, strike_radii, structural_damping_scale: float = 1.0):
    """Build the coupled rail-bench modal bank from the Ritz model."""
    m = SimpleNamespace(mat=mat, geom=geom, points=points, table=table,
                        contact_load=contact_load, strike_radii=strike_radii,
                        structural_damping_scale=structural_damping_scale)
    _rail_basis(m)
    _rail_plate(m)
    _rail_pickup(m)
    _rail_supports(m)
    if not _rail_radiate(m):
        return ModalBank(m.f, m.f.copy(), m.f.copy(), m.f.copy(),
                         np.empty((len(m.points), 0)), (), m.f.copy())
    _rail_damp(m)
    # Preserve the legacy acceleration/velocity readout under the canonical
    # complex convention: old p = Re(g) a/omega - Im(g) v.
    gain = -m.gain.imag + 1j * m.gain.real
    return ModalBank(m.f, m.rt, np.ones_like(m.f), gain, m.drive,
                     m.labels, m.eta)


def _rail_basis(m):
    """Resolve the slab frame, rail span and Legendre trial space."""
    from numpy.polynomial.legendre import Legendre, leggauss

    length, width, h = m.geom.dims_m
    span = m.geom.rail_spacing_m or length
    swap_xy = (m.geom.rail_sep_axis == 1) or (m.geom.rail_spacing_m is not None and span >= length and span < width)
    if swap_xy:
        length, width = width, length
        m.points = m.points[:, [1, 0, 2]] if m.points.shape[1] >= 3 else m.points[:, [1, 0]]
        m.geom = replace(
            m.geom,
            dims_m=(length, width, h),
            fixture_footprint_m=(m.geom.fixture_footprint_m[1], m.geom.fixture_footprint_m[0]) if m.geom.fixture_footprint_m else None,
            fixture_offset_m=(m.geom.fixture_offset_m[1], m.geom.fixture_offset_m[0]),
        )
    if span >= length:
        span = min(span, 0.99 * length)
    q, weights = leggauss(24)
    weights = np.outer(weights, weights).ravel()/4
    # The constraints apply only at the two rail lines. Both overhangs
    # and the transverse edges retain free displacement and free slope.
    node_factor = Legendre([-float(span/length)**2]) + Legendre.basis(1)**2
    xb = [node_factor*Legendre.basis(i) for i in range(10)]
    if m.geom.rail_radius_m:
        # Complete the trial space with finite settlement and rotation at
        # the bearings. The remaining functions vanish on both rail lines.
        xb = [Legendre.basis(0),Legendre.basis(1)] + xb
    yb = [Legendre.basis(i) for i in range(10)]
    m.length, m.width, m.h, m.span = length, width, h, span
    m.q, m.weights, m.xb, m.yb = q, weights, xb, yb


def _rail_plate(m):
    """Assemble the orthotropic plate stiffness, bearing springs and inertia."""
    length, width, h, span = m.length, m.width, m.h, m.span
    q, weights, xb, yb = m.q, m.weights, m.xb, m.yb

    def field(dx, dy):
        xx = np.array([p.deriv(dx)(q)*(2/length)**dx for p in xb])
        yy = np.array([p.deriv(dy)(q)*(2/width)**dy for p in yb])
        return np.einsum("ik,jl->klij",xx,yy).reshape(len(weights),-1)

    def gram(a, b):
        return weighted_inner(a, b, weights)

    phi, dx, dy, xx, xy, yy = [field(i,j) for i,j in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2))]
    axes, shear = _wood_axes(m.mat)
    m.axes, m.shear = axes, shear
    et = axes[2]
    modulus = m.geom.flexural_modulus_pa or m.mat.youngs_pa
    d11 = modulus*h**3/(12*(1-m.mat.poisson**2*et))
    m.d11, m.et = d11, et
    cross = gram(xx,yy)
    area = m.geom.area_m2
    stiffness = area*(d11*(gram(xx,xx)+et*gram(yy,yy)+m.mat.poisson*et*(cross+cross.T))
                      + modulus*shear[2]*h**3/3*gram(xy,xy))
    mass = m.geom.mass_kg
    m.area, m.mass = area, mass
    if m.geom.rail_radius_m:
        # Finite-depth line bearing under gravity preload. The logarithmic
        # compliance is the integral of the plane-strain half-space response
        # from the Hertz half-width to the opposite face of the board.
        radial_modulus = modulus*axes[1]/(1-m.mat.poisson**2*axes[1])
        preload = mass*9.81/2
        half_width = math.sqrt(4*preload*m.geom.rail_radius_m/(PI*radial_modulus*width))
        line_k = PI*width*radial_modulus/(2*math.log1p(4*h/half_width))
        ys = np.array([poly(q) for poly in yb])
        _,w_line = np.polynomial.legendre.leggauss(len(q))
        bearings = []
        rotations = []
        for u_rail in (-span/length,span/length):
            xs = np.array([poly(u_rail) for poly in xb])
            bearing = np.einsum("i,jk->kij",xs,ys).reshape(len(q),-1)
            bearings.append(bearing)
            slope = np.array([poly.deriv()(u_rail)*2/length for poly in xb])
            rotations.append(np.einsum("i,jk->kij",slope,ys).reshape(len(q),-1))
            stiffness += line_k*bearing.T @ (w_line[:,None]/2*bearing)
        m.line_k, m.w_line, m.bearings, m.rotations = line_k, w_line, bearings, rotations
    m.inertia = mass*(gram(phi,phi)+h*h/12*((1+1/(5/6*shear[0]))*gram(dx,dx)
                                          +(1+et/(5/6*shear[1]))*gram(dy,dy)))
    m.stiffness = stiffness
    m.mean = weights @ phi
    m.board_count = len(m.mean)
    m.translation = mass*m.mean


def _rail_pickup(m):
    """Project flat punches onto the slab trial functions."""
    from numpy.polynomial.legendre import leggauss
    length, width = m.length, m.width
    # A flat-ended punch loads a disk with p(r) proportional to
    # 1/sqrt(a^2-r^2). Substitution r=a*sqrt(1-z^2) gives uniform dz.
    offsets = np.zeros((1,2))
    fractions = np.ones(1)
    if m.contact_load and m.contact_load[0].shape == "solid_cylinder":
        z, wz = leggauss(4)
        r = m.contact_load[0].dims_m[0]*np.sqrt(1-((1+z)/2)**2)
        angle = np.arange(16)*2*PI/16
        offsets = (r[:,None,None]*np.column_stack((np.cos(angle),np.sin(angle)))).reshape(-1,2)
        fractions = np.repeat(wz/32,16)
    if m.strike_radii is not None:
        offsets = offsets[None,:,:]*(m.strike_radii/m.contact_load[0].dims_m[0])[:,None,None]
    uv = 2*(m.points[:,None,:2]+offsets)/[length,width]
    inside = np.all(abs(uv)<=1,axis=2)
    fraction = inside*fractions
    # At a plate edge only the overlapping part of the punch loads the slab.
    total = fraction.sum(axis=1,keepdims=True)
    fraction /= np.where(total>0,total,1.)
    uv = np.clip(uv,-1.,1.)
    m.pickup = np.einsum("ikp,jkp,kp->kij",[p(uv[:,:,0]) for p in m.xb],
                         [p(uv[:,:,1]) for p in m.yb],fraction).reshape(len(m.points),len(m.xb)*len(m.yb))
