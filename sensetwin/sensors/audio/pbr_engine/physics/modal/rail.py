"""Rail and wall resonators for the guided tool."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, AUDIO_BAND_HZ, C_AIR, PI, RHO_AIR
from ..bank import ModalBank
from ..listener import BodyRadiationGroup, BodyRadiationSource
from scipy.linalg import eigh
from numpy.polynomial import legendre
from ..bodies import BodyGeometrySpec, _body_material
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


def _wall_basis(geom) -> _WallBasis:
    """Sample the clamped-free wall basis on its quadrature grid."""
    width, height, _ = geom.dims_m
    # Multiplying by the height coordinate enforces the three essential
    # conditions. The free sides and top have natural zero moment/shear
    # conditions in the weak form. Independent rotations retain the shear
    # displacement of a thick cantilever near its clamp.
    order = 6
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
    """Lowest audible modes with unit generalized mass."""
    mode_count = 12  # same modal truncation as the horizontal plate bank
    omega2, vectors = eigh(stiffness, inertia,
                           subset_by_index=(0, mode_count-1))
    audible = (omega2 > 0) & (omega2 <= (2*PI*AUDIO_BAND_HZ)**2)
    return np.sqrt(omega2[audible])/(2*PI), vectors[:order**2, audible]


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
    # Evidence packs the upright face as (world X, world Z, gauge).
    x, z = np.clip(.5+points[:, [0, 2]]/[basis.width, basis.height], 0., 1.).T
    at_x = legendre.legval(2*x-1, basis.coeff).T
    at_z = z[:, None]*legendre.legval(2*z-1, basis.coeff).T
    at_point = ((at_x[:, :, None]*at_z[:, None, :])
                .reshape(len(points), basis.order**2))
    # Sum in the same order for each event, including single-event prefixes.
    drive = np.einsum("ij,jk->ik", at_point, modes)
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


def _wall_table_transmission(table, omega, dz_bend, areal_mass):
    """The same transmission, from the bench description it states."""
    bench = _body_material(table)
    h = table.wall_thickness_m or table.dims_m[2]
    d_table = bench.density_kg_m3*h*_plate_scale(bench, h)**2
    return _wall_foot_transmission(
        d_table, table.mass_kg/table.area_m2, omega, dz_bend, areal_mass)


def _wall_loss(mat, geom, table, hz, gain, k, areal_mass, dz_bend):
    """Structural and foot-junction loss, plus air radiation."""
    omega = 2*PI*hz
    eta = mat.loss_factor_eta*(hz/250.)**mat.eta_freq_exp
    if table is not None:
        transmission, k_wall = _wall_table_transmission(
            table, omega, dz_bend, areal_mass)
        # Diffuse incident flux c_group*E/pi across the bottom edge.
        eta += 2*transmission/(PI*k_wall*geom.dims_m[1])
    eta_air = (2*PI/AIR_IMPEDANCE)*abs(gain)**2/omega
    return eta, eta_air


def _wall_resonator(mat, geom, points, table, damping_scale):
    """Mindlin wall plate clamped only along its foot."""
    basis = _wall_basis(geom)
    stiffness, inertia, dz_bend, areal_mass = _wall_stiffness(
        mat, geom, basis)
    hz, modes = _wall_modes(stiffness, inertia, basis.order)
    drive, gain, k = _wall_aperture(geom, basis, hz, modes, points)
    eta, eta_air = _wall_loss(
        mat, geom, table, hz, gain, k, areal_mass, dz_bend)
    eta = eta*damping_scale + eta_air
    gain /= math.sqrt(max(1., np.sum(eta_air/eta)))
    # Preserve the legacy readout under the canonical complex convention.
    from ..graph.element_wall import WallAperture
    aperture = WallAperture(geom, basis, hz, modes)
    source = BodyRadiationSource((BodyRadiationGroup(
        aperture=aperture,
        indices=tuple(range(len(hz))),
        frequencies=tuple(float(value) for value in hz),
        masses=(1.0,) * len(hz),
    ),), len(hz)).with_scale(1/math.sqrt(max(1., np.sum(eta_air/eta))))
    return ModalBank(hz, np.log(1000.)/(PI*hz*eta), np.ones_like(hz),
                     -gain.imag + 1j*gain.real, drive, ("plate",)*len(hz),
                     eta, radiation_source=source)


__all__ = ["_wall_resonator"]
