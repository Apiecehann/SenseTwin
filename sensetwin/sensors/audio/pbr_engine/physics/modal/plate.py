"""Plate modes, modal mass and the cantilever bank."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR, PI, RHO_AIR
from ..contact import is_shell_contact_model
from ..bank import ModalBank
from ..listener import BodyRadiationGroup, BodyRadiationSource
from ..radiation import PlateAperture
from .block_axes import block_axes
from .shapes import clamped_free_shape, plate_shape


def _cantilever_aperture(span, width, gauge, hz, roots):
    """One live aperture for the tip-normalized bending modes."""
    tip = np.asarray([clamped_free_shape(1.0, root) for root in roots])
    rows = [(index, 0, float(hz[index]), 1.0)
            for index in range(len(hz))]

    def shape(points, index, _):
        u = np.clip(0.5 + points[:, 0] / span, 0.0, 1.0)
        return np.asarray([clamped_free_shape(float(value), roots[index])
                           for value in u]) / tip[index]

    return PlateAperture((span, width, gauge), rows, shape)


def _valid_stock(dimensions):
    if len(dimensions) != 3 or not _lengths(dimensions):
        raise ValueError("Cantilever needs three positive finite lengths")
    return sorted(dimensions, reverse=True)


def _stock(material, dimensions, span, mass):
    if dimensions:
        return _valid_stock(dimensions)
    if not _lengths((span, mass)):
        raise ValueError("Cantilever needs positive finite span and mass")
    width = math.sqrt(mass / (material.density_kg_m3 * span))
    return span, width, width


def _lengths(values):
    return all(math.isfinite(d) and d > 0 for d in values)


def cantilever_bank(material, dimensions, span, mass, dashpot):
    """Euler-Bernoulli clamped-free bending modes referred to tip velocity."""
    if dashpot is not None and (not math.isfinite(dashpot) or dashpot < 0):
        raise ValueError("Cantilever dashpot must be finite and non-negative")
    span, width, gauge = _stock(material, dimensions, span, mass)
    from .beam import bending

    roots = bending("cantilever")
    scale = material.wave_speed_m_s * gauge / (2 * PI * math.sqrt(12))
    hz = roots**2 * scale / span**2
    inertia = np.full(len(hz),material.density_kg_m3*span*width*gauge/4)
    aperture = _cantilever_aperture(span, width, gauge, hz, roots)
    gain = aperture.gain_modal()
    source = BodyRadiationSource((BodyRadiationGroup(
        aperture=aperture,
        indices=tuple(range(len(hz))),
        frequencies=tuple(float(value) for value in hz),
        masses=(1.0,) * len(hz),
    ),), len(hz))
    resistance = 4*PI*np.abs(gain)**2/AIR_IMPEDANCE
    loss = material.loss_factor_eta + (
        resistance + (dashpot or 0.)) / (2 * PI * hz * inertia)
    # Unit tip displacement gives M_j = M/4 and F_j = F.
    return ModalBank(hz,np.log(1000)/(PI*hz*loss),inertia,gain,
                     np.ones((1,len(hz))),("bending",)*len(hz),loss,
                     radiation_source=source)

class WoodShear(NamedTuple):
    """Dimensionless shear moduli on the L-R, R-T and L-T planes."""

    lr: float
    rt: float
    lt: float


def _wood_axes(mat):
    # USDA Wood Handbook, table 5-1, yellow-poplar surrogate.
    if mat.category == "wood":
        return (np.array([1., .092, .043]),
                WoodShear(.075, .011, .069))
    shear = .5/(1+mat.poisson)
    return np.ones(3), WoodShear(shear, shear, shear)


def _wood_shear_between(shear, first, second):
    """Shear ratio for two distinct principal axes numbered L, R, T."""
    if {first, second} == {0, 1}:
        return shear.lr
    if {first, second} == {1, 2}:
        return shear.rt
    return shear.lt

def _bend_family(lengths, i, j, moduli, shear, c):
    length = lengths[i]
    modes = []
    gyration = lengths[j]/math.sqrt(12)
    shear_ratio = _wood_shear_between(shear, i, j)
    from .families import block_orders

    orders = block_orders(length, gyration, moduli[i], shear_ratio)
    for order in orders:
        wave = (order+.5)*PI/length  # free-free bending roots
        modulus_ratio = moduli[i]/(5/6*shear_ratio)
        correction = 1 + (wave*gyration)**2*(1+modulus_ratio)
        modes.append((
            "bend",
            wave**2*gyration*c*math.sqrt(moduli[i]/correction)/(2*PI),
            (i, j, order),
        ))
    return modes


def _block_mode_specs(mat, dims, grain_axis=None):
    """Bulk families of a rectangular block with the axis/order they use."""
    lengths, _ = block_axes(dims, grain_axis)
    moduli, shear = _wood_axes(mat)
    c = mat.wave_speed_m_s
    # Three propagation axes, both polarizations. Rayleigh energy correction
    # includes transverse shear and rotary inertia for thick sections.
    modes = []
    for i, length in enumerate(lengths):
        for j in ((i+1) % 3, (i+2) % 3):
            modes.extend(_bend_family(lengths, i, j, moduli, shear, c))
        modes.append(("axial", c*math.sqrt(moduli[i])/(2*length), (i,)))
        torsion_shear = _wood_shear_between(
            shear, (i+1) % 3, (i+2) % 3,
        )
        modes.append(("torsion", c*math.sqrt(torsion_shear)/(2*length), (i,)))
    return modes


def _block_frequencies(mat, dims, grain_axis=None):
    modes = _block_mode_specs(mat, dims, grain_axis)
    return [(label, hz) for label, hz, _ in modes]

def _plate_scale(mat, thickness):
    return mat.wave_speed_m_s * thickness/math.sqrt(12*(1-mat.poisson**2))

def plate_work_fraction(material, thickness, dashpot):
    """Plate power share with a parallel contact dashpot."""
    impedance = 8 * material.density_kg_m3 * thickness
    impedance *= _plate_scale(material, thickness)
    return impedance/(impedance + max(0.,dashpot))

def _plate_is_clamped(geom) -> bool:
    return geom.shape in {"flat_plate", "closed_hollow_box",
                          "orthotropic_plate"} and geom.support_boundary in {
                              "fixed_static", "edge_clamped"}

def _mean_square(order):
    # Integral of the squared product of the two clamped sine factors.
    return 3 / 8 if order == 1 else .25


def _plate_modal_mass(geom, body_mass: float, m: int, n: int) -> float:
    if _plate_is_clamped(geom):
        nx, ny = _mean_square(m), _mean_square(n)
        return body_mass * nx * ny
    return body_mass / 4.0

def _plate_area_mean(geom, m, n):
    # Each clamped factor is sin(pi*u) sin(m*pi*u). Orthogonality gives
    # zero net volume velocity for every higher clamped trial function.
    if _plate_is_clamped(geom):
        return .25 if m == n == 1 else 0.
    return 4 * (m % 2) * (n % 2) / (PI**2 * m * n)

def _lid_modal_mass(mat, geom, m=1, n=1) -> float:
    if geom.modal_mass_kg is not None:
        panel = geom.modal_mass_kg / _plate_modal_mass(geom, 1., 1, 1)
    else:
        panel = mat.density_kg_m3 * geom.area_m2 * geom.wall_thickness_m
    return min(geom.mass_kg, _plate_modal_mass(geom, panel, m, n))

def _participating_mass(mat, geom, other):
    model = geom.contact_model
    if model == "box":
        return _lid_modal_mass(mat, geom)
    if model == "porous_layer":
        footprint = min(geom.area_m2, other.area_m2)
        return min(geom.mass_kg, mat.density_kg_m3*footprint*geom.dims_m[2])
    return _participating_share(model, geom.mass_kg)


def _participating_share(model, mass):
    return mass/2 if is_shell_contact_model(model) else mass

def _clamped_frequency(mat, a, b, h, m, n):
    # Product of clamped trial functions sin(pi*u) sin(order*pi*u).
    # Integrating curvature and slope separately also handles unequal spans.
    def moments(order, span):
        if order == 1:
            return PI**2/(2*span**2), 2*PI**4/span**4
        return ((order**2+1)*PI**2/(4*span**2),
                (order**4+6*order**2+1)*PI**4/(4*span**4))
    sx, bx = moments(m, a)
    sy, by = moments(n, b)
    axes, shear = _wood_axes(mat)
    cross = (mat.poisson*axes[2]
             + 2*shear.lt*(1-mat.poisson**2*axes[2]))
    bending = mat.youngs_pa*h**3/(12*(1-mat.poisson**2*axes[2]))
    nx = _mean_square(m)
    ny = _mean_square(n)
    inertia = mat.density_kg_m3*h*nx*ny
    stiffness = bending*(bx*ny+axes[2]*by*nx
                          +2*cross*sx*sy)
    return math.sqrt(stiffness/inertia)/(2*PI)


def _orthotropic(geom, mat):
    shapes = {"closed_hollow_box", "flat_plate", "orthotropic_plate"}
    return geom.shape in shapes and mat.category == "wood"


def _shear_scale(geom, h, kx, ky, axes, shear):
    if geom.shape == "closed_hollow_box":
        return 1.
    transverse = kx*kx/shear.lt + ky*ky*axes[2]/shear.lr
    return 1 + h*h*transverse / (12 * (5/6))


def _plate_f(mat, geom, m, n):
    a, b, _ = geom.dims_m
    h = geom.wall_thickness_m or geom.dims_m[2]
    if _plate_is_clamped(geom):
        return _clamped_frequency(mat, a, b, h, m, n)
    if _orthotropic(geom, mat):
        # Sawn lid/plate with the grain along the first dimension (L-T plane).
        # D11, D22, D12, D66 are Kirchhoff rigidities (N m).
        axes, shear = _wood_axes(mat)
        d11 = mat.youngs_pa*h**3/(12*(1-mat.poisson**2*axes[2]))
        d22 = axes[2]*d11
        d12 = mat.poisson*d22
        d66 = mat.youngs_pa*shear.lt*h**3/12
        kx, ky = m*PI/a, n*PI/b
        stiffness = d11*kx**4 + 2*(d12+2*d66)*kx**2*ky**2 + d22*ky**4
        shear_correction = _shear_scale(geom, h, kx, ky, axes, shear)
        inertia = mat.density_kg_m3 * h * shear_correction
        return math.sqrt(stiffness / inertia) / (2 * PI)
    return PI/2*_plate_scale(mat, h)*((m/a)**2+(n/b)**2)

def _sealed_lid_modes(mat, geom, panel_mass):
    """Two-coordinate Rayleigh-Ritz model of the lid and a closed air column.

    Air displacement is alpha*q*(1-z/H) + u*sin(pi*z/H). The first term
    matches the lid's volume velocity and both vanish at the rigid back.
    """
    area = geom.area_m2
    height = geom.dims_m[2]
    alpha = _plate_area_mean(geom, 1, 1)
    air_mass = RHO_AIR*area*height
    inertia = air_mass*np.array([[alpha**2/3, alpha/PI], [alpha/PI, .5]])
    inertia[0, 0] += panel_mass
    bulk = RHO_AIR*C_AIR**2*area/height
    k_lid = panel_mass*(2*PI*_plate_f(mat, geom, 1, 1))**2
    stiffness = np.diag([k_lid+bulk*alpha**2, bulk*PI**2/2])
    chol = np.linalg.cholesky(inertia)
    inverse = np.linalg.solve(chol, np.eye(2))
    eigenvalues, vectors = np.linalg.eigh(inverse @ stiffness @ inverse.T)
    lid_motion = np.linalg.solve(chol.T, vectors)[0]
    return np.sqrt(eigenvalues)/(2*PI), 1/lid_motion**2

def _loaded_cushion_modes(mat, geom, load, load_mat):
    return cushion(mat, geom, load, load_mat)[:2]


def cushion(mat, geom, load, load_mat):
    # Normal compliance per unit area (m/Pa) of the backed mat and loaded body.
    # Linear motion entrains one third of the layer mass.
    h = geom.dims_m[2]
    area = min(geom.area_m2, load.area_m2)
    radius = math.sqrt(area/PI)
    depth = 2*load.radius_m if load.shape == "solid_sphere" else load.dims_m[2]
    from .families import loaded_modes

    return loaded_modes(mat, h, area, depth, load_mat.contact_modulus_pa,
                        load_mat.poisson, load.mass_kg)


def _plate_phi(geom, points, m, n):
    """Evaluate the panel shape on the body's boundary coordinates."""
    return plate_shape(geom.dims_m, _plate_is_clamped(geom), points, m, n)

def _table_modes(mat, geom, max_modes=None):
    from .panel import table

    return iter(table(mat, geom, max_modes))
