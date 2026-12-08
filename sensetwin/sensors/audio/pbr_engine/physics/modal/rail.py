"""Rail and wall resonators for the guided tool."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, AUDIO_BAND_HZ, C_AIR, PI, RHO_AIR
from ..bank import ModalBank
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

from .rail_model import _rail_resonator
from .quadrature import weighted_inner

def _wall_resonator(mat, geom, points, table, damping_scale):
    """Mindlin plate with displacement and both rotations fixed only at the foot."""
    width, height, gauge = geom.dims_m
    gauge = geom.wall_thickness_m or gauge
    # Tensor-product Ritz basis. Multiplying by height coordinate enforces
    # the three essential conditions. The free sides and top have natural
    # zero moment/shear conditions in the weak form. Independent rotations
    # retain the shear displacement of a thick cantilever near its clamp.
    order = 6
    nodes, weights = legendre.leggauss(order+1)
    coeff = np.eye(order)
    basis = legendre.legval(nodes, coeff).T
    deriv = legendre.legval(nodes, legendre.legder(coeff)).T
    u = (nodes[:, None]+1)/2
    shape = np.kron(basis, u*basis)
    dx = np.kron(2*deriv/width, u*basis)
    dz = np.kron(basis, (basis+2*u*deriv)/height)
    area = geom.area_m2
    quad = np.kron(weights, weights)*area/4
    def integral(a, b):
        return weighted_inner(a, b, quad)

    # Upright stock: longitudinal grain along the cantilever, tangential
    # across its width, radial through its gauge. Contact indentation is
    # transverse to the face and does not set its bending modulus.
    axes, shear = _wood_axes(mat)
    young = geom.flexural_modulus_pa or mat.youngs_pa
    dz_bend = young*gauge**3/(12*(1-mat.poisson**2*axes[2]))
    dx_bend = axes[2]*dz_bend
    twist = young*shear[2]*gauge**3/12
    sx, sz = (5/6)*young*gauge*shear[[1, 0]]
    gram = integral(shape, shape)
    xx, zz, xz = integral(dx, dx), integral(dz, dz), integral(dx, dz)
    wx, wz = -sx*integral(dx, shape), -sz*integral(dz, shape)
    cross = mat.poisson*dx_bend*xz + twist*xz.T
    stiffness = np.block([[sx*xx + sz*zz, wx, wz],
                          [wx.T, dx_bend*xx + twist*zz + sx*gram, cross],
                          [wz.T, cross.T, dz_bend*zz + twist*xx + sz*gram]])
    areal_mass = geom.mass_kg/area
    inertia = np.kron(np.diag([1., gauge**2/12, gauge**2/12]), areal_mass*gram)
    mode_count = 12  # same modal truncation as the horizontal plate bank
    omega2, vectors = eigh(stiffness, inertia, subset_by_index=(0, mode_count-1))
    audible = (omega2 > 0) & (omega2 <= (2*PI*AUDIO_BAND_HZ)**2)
    omega = np.sqrt(omega2[audible])
    hz = omega/(2*PI)
    modes = vectors[:order**2, audible]  # unit generalized mass

    # Evidence packs the upright face as (world X, world Z, gauge).
    x, z = np.clip(.5+points[:, [0, 2]]/[width, height], 0., 1.).T
    at_x = legendre.legval(2*x-1, coeff).T
    at_z = z[:, None]*legendre.legval(2*z-1, coeff).T
    at_point = (at_x[:, :, None]*at_z[:, None, :]).reshape(len(points), order**2)
    # Sum in the same order for each event, including single-event prefixes.
    drive = np.einsum("ij,jk->ik", at_point, modes)
    # Rayleigh integral over the face toward the renderer's elevated 1 m
    # microphone. Opposing lobes cancel according to their acoustic phase.
    k = omega/C_AIR
    def aperture_nodes(span):
        return legendre.leggauss(order+1+math.ceil(k.max(initial=0)*span/PI))
    qx, wx = aperture_nodes(width)
    qz, wz = aperture_nodes(height)
    xb = legendre.legval(qx, coeff).T
    zb = (qz[:, None]+1)/2*legendre.legval(qz, coeff).T
    xx, zz = np.meshgrid(qx*width/2, qz*height/2, indexing="ij")
    distance = np.sqrt(1+xx**2+zz**2-2*(xx+zz)/math.sqrt(3)).ravel()
    phase = np.exp(-1j*(distance[:, None]-1)*k)
    surface = (area/4*np.kron(wx, wz)/distance)[:, None]*(np.kron(xb, zb) @ modes)
    # Positive contact pressure pushes into the struck face, away from
    # the microphone in the incident half-space.
    gain = -RHO_AIR*hz*np.sum(surface*phase, axis=0)
    eta = mat.loss_factor_eta*(hz/250.)**mat.eta_freq_exp
    if table is not None:
        # Rotational line impedance at zero junction translation is
        # (1+i)*D*k/omega. Both sides of the bench absorb work at the same
        # angular velocity. Including the evanescent wave at each root
        # gives power transmission 2*R1*R2/(R1+R2)^2.
        bench = _body_material(table)
        h = table.wall_thickness_m or table.dims_m[2]
        d_table = bench.density_kg_m3*h*_plate_scale(bench, h)**2
        k_wall = (areal_mass*omega**2/dz_bend)**.25
        k_table = (table.mass_kg/table.area_m2*omega**2/d_table)**.25
        r_wall, r_table = dz_bend*k_wall, 2*d_table*k_table
        transmission = 2*r_wall*r_table/(r_wall+r_table)**2
        # Diffuse incident flux c_group*E/pi across the bottom edge.
        eta += 2*transmission/(PI*k_wall*height)
    eta_air = (2*PI/AIR_IMPEDANCE)*abs(gain)**2/omega
    eta = eta*damping_scale + eta_air
    gain /= math.sqrt(max(1., np.sum(eta_air/eta)))
    sign = np.where(gain.real < 0, -1., 1.)
    return ModalBank(hz, 2*np.log(1000.)/(omega*eta), np.ones_like(hz),
                     abs(gain.real), drive*sign, ("plate",)*len(hz), eta, gain.imag*sign)


__all__ = ["_rail_resonator", "_wall_resonator"]
