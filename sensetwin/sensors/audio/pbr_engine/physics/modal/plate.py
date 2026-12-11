"""Plate modes, modal mass and the cantilever bank."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from ...core.constants import AIR_IMPEDANCE, AUDIO_BAND_HZ, C_AIR, PI, RHO_AIR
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


def cantilever_bank(material, dimensions, span, mass, dashpot):
    """Euler-Bernoulli clamped-free bending modes referred to tip velocity."""
    if dashpot is not None and (not math.isfinite(dashpot) or dashpot < 0):
        raise ValueError("Cantilever dashpot must be finite and non-negative")
    if dimensions:
        if len(dimensions) != 3 or not all(math.isfinite(d) and d > 0 for d in dimensions):
            raise ValueError("Cantilever dimensions must be three positive finite lengths")
        span, width, gauge = sorted(dimensions, reverse=True)
    else:
        if not (math.isfinite(span) and span > 0 and math.isfinite(mass) and mass > 0):
            raise ValueError("Cantilever span and mass must be positive and finite")
        # Square stock of the known mass and free length.
        width = gauge = math.sqrt(mass/(material.density_kg_m3*span))
    # Roots of cos(beta)*cosh(beta)=-1. Higher roots approach (n-1/2)*pi.
    beta = np.arange(.5,16)*PI
    for _ in range(6):
        beta -= (np.cos(beta)+1/np.cosh(beta))/(-np.sin(beta)-np.tanh(beta)/np.cosh(beta))
    hz = beta**2*material.wave_speed_m_s*gauge/(2*PI*math.sqrt(12)*span**2)
    keep = hz < AUDIO_BAND_HZ
    hz, roots = hz[keep], beta[keep]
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
    loss = material.loss_factor_eta+(resistance+(dashpot or 0.))/(2*PI*hz*inertia)
    # Modes are normalized to unit tip displacement (M_j = M/4), so generalized tip force is F_j = F.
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
            gyration = lengths[j]/math.sqrt(12)
            shear_ratio = _wood_shear_between(shear, i, j)
            for order in range(1, 4):
                wave = (order+.5)*PI/length  # free-free bending roots
                modulus_ratio = moduli[i]/(5/6*shear_ratio)
                correction = 1 + (wave*gyration)**2*(1+modulus_ratio)
                modes.append((
                    "bend",
                    wave**2*gyration*c*math.sqrt(moduli[i]/correction)/(2*PI),
                    (i, j, order),
                ))
        modes.append(("axial", c*math.sqrt(moduli[i])/(2*length), (i,)))
        torsion_shear = _wood_shear_between(
            shear, (i+1) % 3, (i+2) % 3,
        )
        modes.append(("torsion", c*math.sqrt(torsion_shear)/(2*length), (i,)))
    return modes + _weyl_modes(c, lengths, shear, min(f for _, f, _ in modes))


def _weyl_modes(c, lengths, shear, f0):
    """Stratify the unresolved finite-size mobility continuum."""
    # Finite-size Weyl counting with line, surface and bulk terms. The 18
    # quadrature samples are statistical, not exact eigenvalues.
    if f0 >= AUDIO_BAND_HZ:
        return []
    # Smoothly extend the unresolved branch through the short-stock crossover.
    upper = min(AUDIO_BAND_HZ, math.hypot(5800., f0))
    grid = np.linspace(f0, upper, 128)
    q = grid/(c*math.sqrt(float(np.min(shear))))
    count = (sum(lengths)*q
             + sum(lengths*np.roll(lengths, 1))*PI*q**2
             + (4*PI/3)*np.prod(lengths)*q**3)
    i = np.arange(18)
    quantile = (i + .25 + .5*np.mod((i+1)*math.sqrt(2), 1))/len(i)
    freqs = np.interp(count[0]+quantile*(count[-1]-count[0]), count, grid)
    return [("weyl", f, (index,)) for index, f in enumerate(freqs)]


def _block_frequencies(mat, dims, grain_axis=None):
    modes = _block_mode_specs(mat, dims, grain_axis)
    return [(label, hz) for label, hz, _ in modes]

def _plate_scale(mat, thickness):
    return mat.wave_speed_m_s * thickness/math.sqrt(12*(1-mat.poisson**2))

def plate_work_fraction(material, thickness, dashpot):
    """Share of interface power entering a plate in parallel with a contact dashpot."""
    impedance = 8*material.density_kg_m3*thickness*_plate_scale(material,thickness)
    return impedance/(impedance + max(0.,dashpot))

def _plate_is_clamped(geom) -> bool:
    return geom.shape in {"flat_plate", "closed_hollow_box",
                          "orthotropic_plate"} and geom.support_boundary in {
                              "fixed_static", "edge_clamped"}

def _plate_modal_mass(geom, body_mass: float, m: int, n: int) -> float:
    if _plate_is_clamped(geom):
        # Peak-normalized trial function sin(pi*u)*sin(m*pi*u): integral of square is 3/8 for m=1, 1/4 for m>=2.
        nx = 3.0 / 8.0 if m == 1 else 0.25
        ny = 3.0 / 8.0 if n == 1 else 0.25
        return body_mass * nx * ny
    return body_mass / 4.0

def _plate_area_mean(geom, m, n):
    # Each clamped factor is sin(pi*u) sin(m*pi*u). Orthogonality gives
    # zero net volume velocity for every higher clamped trial function.
    if _plate_is_clamped(geom):
        return .25 if m == n == 1 else 0.
    return 4/(PI**2*m*n) if m % 2 and n % 2 else 0.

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

def _plate_f(mat, geom, m, n):
    a, b, _ = geom.dims_m
    h = geom.wall_thickness_m or geom.dims_m[2]
    if _plate_is_clamped(geom):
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
        nx = 3.0/8.0 if m == 1 else 0.25
        ny = 3.0/8.0 if n == 1 else 0.25
        inertia = mat.density_kg_m3*h*nx*ny
        stiffness = bending*(bx*ny+axes[2]*by*nx
                              +2*cross*sx*sy)
        return math.sqrt(stiffness/inertia)/(2*PI)
    if (geom.shape in {"closed_hollow_box", "flat_plate",
                       "orthotropic_plate"} and mat.category == "wood"):
        # Sawn lid/plate with the grain along the first dimension (L-T plane).
        # D11, D22, D12, D66 are orthotropic Kirchhoff bending rigidities (N m).
        axes, shear = _wood_axes(mat)
        d11 = mat.youngs_pa*h**3/(12*(1-mat.poisson**2*axes[2]))
        d22 = axes[2]*d11
        d12 = mat.poisson*d22
        d66 = mat.youngs_pa*shear.lt*h**3/12
        kx, ky = m*PI/a, n*PI/b
        stiffness = d11*kx**4 + 2*(d12+2*d66)*kx**2*ky**2 + d22*ky**4
        shear_correction = 1.
        if geom.shape != "closed_hollow_box":
            transverse = kx*kx/shear.lt+ky*ky*axes[2]/shear.lr
            shear_correction += h*h*transverse/(12*(5/6))
        return math.sqrt(stiffness/(mat.density_kg_m3*h*shear_correction))/(2*PI)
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
    # Normal compliance per unit area (m/Pa) of the backed mat and loaded body.
    # A linear through-thickness velocity field entrains one third of the layer mass.
    h = geom.dims_m[2]
    area = min(geom.area_m2, load.area_m2)
    radius = math.sqrt(area/PI)
    depth = 2*load.radius_m if load.shape == "solid_sphere" else load.dims_m[2]
    compliance = (h*(1-mat.poisson**2)/mat.contact_modulus_pa
                  + depth*(1-load_mat.poisson**2)/load_mat.contact_modulus_pa)
    areal_mass = load.mass_kg/area + mat.density_kg_m3*h/3
    shear = mat.contact_modulus_pa/(2*(1+mat.poisson))
    # First three axisymmetric lateral lobes on a freely draining circular patch.
    roots = np.array([0., 3.831706, 7.015587])
    stiffness = 1/compliance + shear*h/3*(roots/radius)**2
    return np.sqrt(stiffness/areal_mass)/(2*PI), areal_mass*area

def _plate_phi(geom, points, m, n):
    """Evaluate the panel shape on the body's boundary coordinates."""
    return plate_shape(geom.dims_m, _plate_is_clamped(geom), points, m, n)

def _table_modes(mat, geom, max_modes: int = 12, in_band: bool = True):
    """The plate's computed modal table, in the audio band unless asked for all.

    ``in_band=False`` states every computed mode, including the ones above the
    band. An element uses it to say what it computed when none of its modes is
    audible, so the assembler can report a silent body instead of a missing one.
    """
    # Enumerate a rotation-invariant symmetric index set, sort by frequency,
    # and keep degenerate partners together at the truncation boundary.
    cands = []
    for m in range(1, 6):
        for n in range(1, 6):
            hz = _plate_f(mat, geom, m, n)
            if 0.0 < hz and (not in_band or hz <= AUDIO_BAND_HZ):
                cands.append((hz, min(m, n), max(m, n), m, n))
    cands.sort()
    if len(cands) > max_modes:
        cutoff_hz = cands[max_modes - 1][0]
        cands = [c for c in cands if c[0] <= cutoff_hz * (1.0 + 1.0e-9)]
    for hz, _, _, m, n in cands:
        yield m, n, hz
