"""Rail and wall resonators for the guided tool."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import C_AIR, PI, RHO_AIR
from ..bank import ModalBank
from ..listener import BodyRadiationGroup, BodyRadiationSource
from numpy.polynomial import legendre
from .plate import _wood_axes
from .quadrature import weighted_inner

from dataclasses import dataclass


@dataclass(frozen=True)
class _WallBasis:
    """Tensor-product Ritz basis with the foot clamp built into the weights."""

    order: int
    coeff: np.ndarray
    shape: np.ndarray
    dx: np.ndarray
    dz: np.ndarray
    quad: np.ndarray
    area: float
    width: float
    height: float


def _wall_basis(geom, order=6) -> _WallBasis:
    """Sample the clamped-free wall basis on its quadrature grid."""
    width, height, _ = geom.dims_m
    # Multiplying by the height coordinate enforces the three essential
    # conditions. The free sides and top have natural zero moment/shear
    # conditions in the weak form. Independent rotations retain the shear
    # displacement of a thick cantilever near its clamp.
    nodes, weights = legendre.leggauss(order+1)
    coeff = np.eye(order)
    basis = legendre.legval(nodes, coeff).T
    deriv = legendre.legval(nodes, legendre.legder(coeff)).T
    u = (nodes[:, None]+1)/2
    shape = np.kron(basis, u*basis)
    dx = np.kron(2*deriv/width, u*basis)
    dz = np.kron(basis, (basis+2*u*deriv)/height)
    quad = np.kron(weights, weights)*geom.area_m2/4
    return _WallBasis(order, coeff, shape, dx, dz, quad, geom.area_m2,
                      width, height)


def _wall_stiffness(mat, geom, basis):
    """Mindlin stiffness and inertia for displacement plus both rotations."""
    gauge = geom.wall_thickness_m or geom.dims_m[2]
    # Upright stock: longitudinal grain along the cantilever, tangential
    # across its width, radial through its gauge. Contact indentation is
    # transverse to the face and does not set its bending modulus.
    axes, shear = _wood_axes(mat)
    young = geom.flexural_modulus_pa or mat.youngs_pa
    dz_bend = young*gauge**3/(12*(1-mat.poisson**2*axes[2]))
    dx_bend = axes[2]*dz_bend
    twist = young*shear.lt*gauge**3/12
    sx, sz = (5/6)*young*gauge*np.array([shear.lr, shear.lt])

    def integral(a, b):
        return weighted_inner(a, b, basis.quad)

    gram = integral(basis.shape, basis.shape)
    xx = integral(basis.dx, basis.dx)
    zz = integral(basis.dz, basis.dz)
    xz = integral(basis.dx, basis.dz)
    wx = -sx*integral(basis.dx, basis.shape)
    wz = -sz*integral(basis.dz, basis.shape)
    cross = mat.poisson*dx_bend*xz + twist*xz.T
    stiffness = np.block([[sx*xx + sz*zz, wx, wz],
                          [wx.T, dx_bend*xx + twist*zz + sx*gram, cross],
                          [wz.T, cross.T, dz_bend*zz + twist*xx + sz*gram]])
    areal_mass = geom.mass_kg/geom.area_m2
    inertia = np.kron(np.diag([1., gauge**2/12, gauge**2/12]),
                      areal_mass*gram)
    return stiffness, inertia, dz_bend, areal_mass


def _wall_modes(stiffness, inertia, order):
    """All positive Mindlin modes, including rotary inertia."""
    from ..numeric_physical import modes

    omega2, vectors = modes(stiffness, inertia)
    if np.any(omega2 <= 0):
        raise ArithmeticError("non-positive clamped wall stiffness")
    return np.sqrt(omega2) / (2 * PI), vectors[:order**2]


def _wall_drive(basis, modes, points, gauge):
    # Average over a gauge-wide square, clipped at the plate perimeter.
    dims = np.array([basis.width, basis.height])
    centre = np.clip(.5 + points[:, [0, 2]] / dims, 0, 1)
    low = np.maximum(centre - .5 * gauge / dims, 0)
    high = np.minimum(centre + .5 * gauge / dims, 1)
    q, w = legendre.leggauss(basis.order + 1)
    sample = low + .5 * (1 + q[:, None, None]) * (high - low)
    values = legendre.legval(2 * sample - 1, basis.coeff)
    xb = np.einsum("q,iqp->pi", .5 * w, values[:, :, :, 0])
    zb = np.einsum("q,qp,iqp->pi", .5 * w, sample[:, :, 1],
                   values[:, :, :, 1])
    averaged = (xb[:, :, None] * zb[:, None, :]).reshape(len(points), -1)
    return np.einsum("ij,jk->ik", averaged, modes)


def wall_solution(geom, mat, points):
    from .convergence import refine

    # A later strike must never change the basis of an earlier one.
    width, height, gauge = geom.dims_m
    grid = np.array([-.5, 0., .5])
    probes = np.array([(x, 0., z) for x in width*grid for z in height*grid])

    def trial(order):
        basis = _wall_basis(geom, order)
        k, m, bend, _ = _wall_stiffness(mat, geom, basis)
        hz, modes = _wall_modes(k, m, order)
        drive = _wall_drive(basis, modes, probes, gauge)
        return (basis, bend, hz, modes), hz, drive.T

    basis, bend, hz, modes = refine(trial, range(4, 25, 2))
    drive = _wall_drive(basis, modes, points, gauge)
    return basis, bend, hz, modes, drive


def _wall_surface(basis, modes, k, receiver):
    """Area-weighted mode velocities at the aperture quadrature nodes."""
    def aperture_nodes(span):
        order = basis.order
        return legendre.leggauss(order+1+math.ceil(k.max(initial=0)*span/PI))

    qx, wx = aperture_nodes(basis.width)
    qz, wz = aperture_nodes(basis.height)
    xb = legendre.legval(qx, basis.coeff).T
    zb = (qz[:, None]+1)/2*legendre.legval(qz, basis.coeff).T
    xx, zz = np.meshgrid(qx*basis.width/2, qz*basis.height/2,
                         indexing="ij")
    points = np.column_stack((xx.ravel(), np.zeros(xx.size), zz.ravel()))
    distance = np.linalg.norm(points-np.asarray(receiver), axis=1)
    weights = (basis.area/4*np.kron(wx, wz)/distance)[:, None]
    return weights*(np.kron(xb, zb) @ modes), distance


def _wall_aperture(geom, basis, hz, modes, points, receiver=None):
    """Rayleigh integral over the face toward the stated microphone."""
    if receiver is None:
        receiver = np.full(3, 1.0/math.sqrt(3.0))
    drive = _wall_drive(basis, modes, points, geom.dims_m[2])
    k = 2*PI*hz/C_AIR
    surface, distance = _wall_surface(basis, modes, k, receiver)
    # Opposing lobes cancel according to their acoustic phase.
    phase = np.exp(-1j*(distance[:, None]-1)*k)
    # Positive contact pressure pushes into the struck face, away from
    # the microphone in the incident half-space.
    gain = -0.5*RHO_AIR*hz*np.sum(surface*phase, axis=0)
    return drive, gain, k


def _wall_foot_transmission(d_table, table_areal_mass, omega, dz_bend,
                            areal_mass):
    """Power transmission through the rotational line impedance at the foot.

    ``d_table`` is the table's bending stiffness per unit width and
    ``table_areal_mass`` its mass per unit area. Rotational line impedance
    at zero junction translation is (1+i)*D*k/omega; both sides of the
    bench absorb work at the same angular velocity, and the evanescent wave
    at each root gives 2*R1*R2/(R1+R2)^2.
    """
    k_wall = (areal_mass*omega**2/dz_bend)**.25
    k_table = (table_areal_mass*omega**2/d_table)**.25
    r_wall, r_table = dz_bend*k_wall, 2*d_table*k_table
    return 2*r_wall*r_table/(r_wall+r_table)**2, k_wall


def _wall_resonator(mat, geom, points, table, damping_scale):
    """Read the same clamped wall modes and radiation as a graph wall."""
    from ..graph.body_builders import build_wall
    from ..graph.body_scene import BodyContext
    from ..graph.element_wall import wall_projection

    if not math.isfinite(damping_scale) or damping_scale < 0:
        raise ValueError("Wall damping scale must be finite and nonnegative")
    context = BodyContext(geom, mat, tuple(map(tuple, points)), table)
    spec, = build_wall(context).elements
    wall, gain = wall_projection(spec, mat, geom)
    hz = wall.aperture.frequencies
    drive = np.array([wall.port_maps[p.id][:, 0] for p in spec.ports])
    drive = drive.reshape(len(points), len(hz))
    eta = (wall.damping_eta * damping_scale
           + wall.radiation_resistance / (2 * PI * hz))
    source = BodyRadiationSource((BodyRadiationGroup(
        aperture=wall.aperture,
        indices=tuple(range(len(hz))),
        frequencies=tuple(float(value) for value in hz),
        masses=(1.0,) * len(hz),
    ),), len(hz))
    return ModalBank(
        hz, np.log(1000.) / (PI * hz * eta), np.ones_like(hz),
        gain, drive, wall.labels, eta, radiation_source=source,
        radiation_resistance=wall.radiation_resistance)


__all__ = ["_wall_resonator"]
