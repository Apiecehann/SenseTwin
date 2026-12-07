"""SI contact excitation, modal mobility and one-metre free-field radiation."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import NamedTuple, Sequence

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import eigh

from .si_materials import SIMaterialPrior, resolve_si_material

C_AIR = 343.0
RHO_AIR = 1.204
AIR_IMPEDANCE = RHO_AIR * C_AIR
PI = math.pi
AUDIO_BAND_HZ = 20_000.0
SHAPES = {"solid_block", "solid_sphere", "closed_hollow_box", "open_cyl_vessel",
          "thin_bowl_shell", "porous_mat", "flat_table", "flat_plate", "solid_cylinder",
          "fixed_wall", "wire_rack", "stair_tread"}
SHELLS = {"open_cyl_vessel", "thin_bowl_shell"}


@dataclass(frozen=True)
class BodyGeometrySpec:
    material: str
    shape: str
    mass_kg: float
    dims_m: tuple[float, float, float]
    wall_thickness_m: float = 0.0
    support_boundary: str = "free"
    contact_radius_m: float | None = None
    mount_damping_ns_m: float = field(default=0.0, repr=False)

    is_static: bool = field(default=False, repr=False)
    face_indentation: bool = field(default=False, repr=False)
    modal_mass_kg: float | None = field(default=None, repr=False)
    floor_radius_m: float | None = field(default=None, repr=False)
    rail_spacing_m: float | None = field(default=None, repr=False)
    rail_sep_axis: int = field(default=0, repr=False)
    fixture_offset_m: tuple[float,float] = field(default=(0.,0.), repr=False)
    rail_radius_m: float | None = field(default=None, repr=False)
    fixture_thickness_m: float | None = field(default=None, repr=False)
    fixture_footprint_m: tuple[float,float] | None = field(default=None, repr=False)
    fixture_mass_kg: float = field(default=0., repr=False)
    flexural_modulus_pa: float | None = field(default=None, repr=False)
    material_prior: SIMaterialPrior | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if isinstance(self.material, SIMaterialPrior):
            prior_obj = self.material
            object.__setattr__(self, "material", prior_obj.name)
            if self.material_prior is None:
                object.__setattr__(self, "material_prior", prior_obj)
        elif self.material_prior is not None and self.material_prior.name != self.material:
            object.__setattr__(self, "material_prior", None)
        if self.shape not in SHAPES or self.support_boundary not in {
            "free", "table_resting", "edge_clamped", "nested_in_vessel", "rail_supported", "fixed_static", "wire_rack"
        }:
            raise ValueError("Unknown body shape or mechanical boundary")
        if len(self.dims_m) != 3 or not all(math.isfinite(x) and x > 0 for x in (*self.dims_m, self.mass_kg)):
            raise ValueError("A body needs positive finite mass and three positive dimensions")
        if not math.isfinite(self.wall_thickness_m) or self.wall_thickness_m < 0:
            raise ValueError("Invalid wall thickness")
        if self.shape in SHELLS | {"closed_hollow_box"} and self.wall_thickness_m <= 0:
            raise ValueError("A shell requires a positive wall thickness")
        if self.contact_radius_m is not None and (not math.isfinite(self.contact_radius_m) or self.contact_radius_m <= 0):
            raise ValueError("Invalid contact curvature radius")
        if self.modal_mass_kg is not None and (not math.isfinite(self.modal_mass_kg) or self.modal_mass_kg <= 0):
            raise ValueError("Invalid modal mass")
        if self.floor_radius_m is not None and (not math.isfinite(self.floor_radius_m) or self.floor_radius_m <= 0):
            raise ValueError("Invalid floor radius")
        if self.flexural_modulus_pa is not None and (not math.isfinite(self.flexural_modulus_pa) or self.flexural_modulus_pa <= 0):
            raise ValueError("Invalid flexural modulus")
        if not math.isfinite(self.mount_damping_ns_m) or self.mount_damping_ns_m < 0:
            raise ValueError("Invalid mount damping")

    @property
    def area_m2(self):
        x, y, _ = self.dims_m
        return PI * x*x if self.shape in SHELLS | {"solid_sphere", "solid_cylinder"} else x*y

    @property
    def radius_m(self):
        return math.sqrt(self.area_m2 / PI)

    @property
    def curvature_m(self):
        if self.contact_radius_m is not None:
            return self.contact_radius_m
        if self.shape in SHELLS | {"solid_sphere"}:
            return self.dims_m[0]
        if self.shape == "solid_block":
            return min(self.dims_m[:2]) * .5  # equivalent face curvature without edge metrology
        return math.inf

    @classmethod
    def cylinder(cls, mat, mass, radius, height, floor, boundary="free", *, mount_damping_ns_m=0.):
        # dims[2] is cylindrical wall gauge. wall_thickness_m specifies the end plate.
        wall = (mass / mat.density_kg_m3 - PI*radius**2*floor) / (2*PI*radius*height)
        if not 0 < wall < radius:
            raise ValueError("Vessel mass is inconsistent with the specified floor, radius and height")
        return cls(mat.name, "open_cyl_vessel", mass, (radius, height, wall), floor, boundary,
                   mount_damping_ns_m=mount_damping_ns_m, material_prior=mat)


def _body_material(geom: BodyGeometrySpec) -> SIMaterialPrior:
    if geom.material_prior is not None and geom.material_prior.name == geom.material:
        return geom.material_prior
    return resolve_si_material(geom.material)


class ContactLaw(NamedTuple):
    k_hertz: float
    diss_hc: float
    shape_alpha: float
    e_star_pa: float
    tau_c_s: float


def reduced_modulus(mat_a, mat_b):
    return 1.0 / sum((1.0-m.poisson**2)/m.contact_modulus_pa for m in (mat_a, mat_b))


def _contact_radius(a, b):
    curvature = 1/a.curvature_m + 1/b.curvature_m
    return 1/curvature if curvature else min(a.radius_m, b.radius_m)


def hertz_duration(mass, curvature_radius, modulus, normal_speed):
    """Elastic contact time for the reduced mass and curvature, in seconds."""
    if not all(math.isfinite(x) and x > 0 for x in (mass, curvature_radius, modulus)):
        raise ValueError("hertz_duration requires positive finite mass, radius and modulus")
    if not math.isfinite(normal_speed) or normal_speed < 0:
        raise ValueError("hertz_duration requires finite non-negative normal speed")
    if normal_speed == 0.0:
        return math.inf
    return 2.87*(mass**2/(curvature_radius*modulus**2*normal_speed))**.2


def _hc_b_from_restitution(restitution: float) -> float:
    """Solve exact Hunt-Crossley restitution relation -b*e - ln(1 - b*e) = b - ln(1 + b) for b = diss_hc * v."""
    e = min(max(float(restitution), 1.0e-4), 1.0)
    if e >= 1.0 - 1.0e-12:
        return 0.0
    # Monotonic root strictly inside (0, 1/e): h(b) = -b*e - ln(1-b*e) - (b - ln(1+b)).
    lo = 0.0
    hi = (1.0 - 1.0e-12) / e
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        u = mid * e
        val = (-u - math.log1p(-u)) - (mid - math.log1p(mid))
        if val < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def _restitution_from_hc_b(b: float) -> float:
    """Invert exact Hunt-Crossley restitution e(b) from b = diss_hc * v >= 0."""
    b = max(0.0, float(b))
    if b <= 1.0e-12:
        return 1.0
    rhs = b - math.log1p(b)
    # Solve -u - ln(1 - u) = rhs for u = b*e in (0, 1).
    lo = 0.0
    hi = 1.0 - 1.0e-15
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = -mid - math.log1p(-mid)
        if val < rhs:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-12:
            break
    return min(1.0, max(0.0, 0.5 * (lo + hi) / b))


def _solve_monotone_work_root(delta_hi: float, work: float, eval_fn) -> float:
    """Safeguarded Newton-bisection for strictly increasing f(d) - work = 0 on (0, delta_hi]."""
    lo = 0.0
    hi = float(delta_hi)
    d = 0.5 * hi
    for _ in range(60):
        val, deriv = eval_fn(d)
        err = val - work
        if abs(err) <= 1.0e-12 * work or hi - lo <= 1.0e-14 * max(hi, 1.0e-30):
            break
        if err < 0.0:
            lo = d
        else:
            hi = d
        cand = d - err / deriv if deriv > 0.0 else 0.5 * (lo + hi)
        if lo < cand < hi:
            d = cand
        else:
            d = 0.5 * (lo + hi)
    return d


def compute_two_body_contact_law(mat_a, mat_b, geom_a, geom_b, v_impact_m_s,
                                 m_eff_kg, contact_kd=None, local_flex_compliance_m_n=0.0, *, pair_contact_radius_m=None):
    """Hertz coefficient in N/m^1.5, HC velocity coefficient in s/m, contact duration in s."""
    v, m = v_impact_m_s, m_eff_kg
    if not all(math.isfinite(x) and x > 0 for x in (m, v)):
        raise ValueError("Contact requires positive finite reduced mass and approach speed")
    if not math.isfinite(local_flex_compliance_m_n) or local_flex_compliance_m_n < 0:
        raise ValueError("Invalid series compliance")
    if contact_kd is not None and not math.isfinite(contact_kd):
        raise ValueError("Invalid contact dashpot")
    inverse = sum((1-mat.poisson**2)/(mat.contact_modulus_perp_pa if body.face_indentation else mat.contact_modulus_pa)
                  for mat, body in ((mat_a, geom_a), (mat_b, geom_b)))
    e_star = 1/inverse
    radius = _contact_radius(geom_a, geom_b) if pair_contact_radius_m is None else pair_contact_radius_m
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Pair curvature radius must be positive and finite")
    k = 4/3 * e_star * math.sqrt(radius)
    tau = hertz_duration(m,radius,e_star,v)
    work = .5*m*v*v
    # Match total indentation at the elastic energy turning point. Only linear
    # compliances (m/N) are added. E* remains the intrinsic surface-pair value.
    delta = (1.25*m*v*v/k)**.4
    for geom, mat in ((geom_a, mat_a), (geom_b, mat_b)):
        if geom.is_static and geom.shape == "porous_mat":
            # Thin-layer compression under a paraboloid adds a force B*delta^2.
            # Bracket positive root on (0, delta_H] and converge to relative work tolerance.
            modulus = mat.contact_modulus_pa*(1-mat.poisson)/((1+mat.poisson)*(1-2*mat.poisson))
            base = PI*modulus*radius/geom.dims_m[2]
            delta = _solve_monotone_work_root(
                delta, work,
                lambda d, _k=k, _b=base: (.4*_k*d**2.5 + _b*d**3/3.0, _k*d**1.5 + _b*d**2),
            )
            k_bonded = work/(.4*delta**2.5)
            tau *= (k/k_bonded)**.4
            k = k_bonded
    if local_flex_compliance_m_n > 0.0:
        # Exact series turning-point energy balance: W = (2/5) k d^(5/2) + (1/2) C (k d^(3/2))^2.
        # Fit the equivalent Hertz law to the exact turning-point peak force F_peak = k * d^(3/2)
        # at energy W so linear-compliance-dominated shell/lid impacts never overshoot peak force.
        c_ser = float(local_flex_compliance_m_n)
        d_hertz = _solve_monotone_work_root(
            delta, work,
            lambda d, _k=k, _c=c_ser: (.4*_k*d**2.5 + .5*_c*(_k**2)*d**3, _k*d**1.5 + 1.5*_c*(_k**2)*d**2),
        )
        f_exact = k * (d_hertz ** 1.5)
        stiffness = (f_exact ** 2.5) / ((2.5 * work) ** 1.5)
        tau *= (k/stiffness)**.4
    else:
        stiffness = k
    loss = max(mat_a.loss_factor_eta, mat_b.loss_factor_eta)
    damping_scale = math.sqrt(1 + max(0., contact_kd or 0.) * tau / m)
    restitution = math.exp(-.5*PI*loss*damping_scale)
    diss_hc = _hc_b_from_restitution(restitution) / v
    return ContactLaw(stiffness, diss_hc, 1.5, e_star, tau)


@dataclass(frozen=True)
class ModalBank:
    frequency_hz: np.ndarray
    rt60_s: np.ndarray
    mass_kg: np.ndarray
    gain_rad: np.ndarray          # Pa/(m/s), at 1 m
    per_event_pickup_gains: np.ndarray  # generalized force / applied contact force
    labels: tuple[str, ...]
    loss_eta: np.ndarray
    quadrature_gain: np.ndarray | None = None
    plate_wavenumbers: np.ndarray | None = None  # (kx, ky) in rad/m, aligned with the sorted modes

    def __post_init__(self):
        f = np.asarray(self.frequency_hz, dtype=float)
        rt = np.asarray(self.rt60_s, dtype=float)
        m = np.asarray(self.mass_kg, dtype=float)
        g = np.asarray(self.gain_rad, dtype=float)
        eta = np.asarray(self.loss_eta, dtype=float)
        p = np.asarray(self.per_event_pickup_gains, dtype=float)
        n = len(f)
        if f.ndim != 1 or rt.shape != (n,) or m.shape != (n,) or g.shape != (n,) or eta.shape != (n,):
            raise ValueError("ModalBank 1D arrays must share identical mode count")
        if p.ndim != 2 or p.shape[1] != n:
            raise ValueError("ModalBank per_event_pickup_gains must have shape (n_events, n_modes)")
        if len(self.labels) != n:
            raise ValueError("ModalBank labels length must match mode count")
        if self.plate_wavenumbers is not None and np.shape(self.plate_wavenumbers) != (n, 2):
            raise ValueError("Plate wavevectors must align with the modal bank")
        if n > 0:
            if not (np.all(np.isfinite(f)) and np.all(f > 0)):
                raise ValueError("ModalBank frequencies must be finite and positive")
            if not (np.all(np.isfinite(rt)) and np.all(rt > 0)):
                raise ValueError("ModalBank rt60_s must be finite and positive")
            if not (np.all(np.isfinite(m)) and np.all(m > 0)):
                raise ValueError("ModalBank mass_kg must be finite and positive")
            if not (np.all(np.isfinite(g)) and np.all(g >= 0)):
                raise ValueError("ModalBank gain_rad must be finite and non-negative")
            if not (np.all(np.isfinite(eta)) and np.all(eta > 0)):
                raise ValueError("ModalBank loss_eta must be finite and positive")
        if not np.all(np.isfinite(p)):
            raise ValueError("ModalBank per_event_pickup_gains must be finite")
        if self.quadrature_gain is not None:
            q = np.asarray(self.quadrature_gain, dtype=float)
            if q.shape != (n,) or not np.all(np.isfinite(q)):
                raise ValueError("ModalBank quadrature_gain must be finite and match mode count")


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
    hz = hz[hz < AUDIO_BAND_HZ]
    inertia = np.full(len(hz),material.density_kg_m3*span*width*gauge/4)
    area = span*width/(2*np.arange(len(hz))+1)
    ka = 2*PI*hz*np.sqrt(area/PI)/C_AIR
    resistance = AIR_IMPEDANCE*area*ka**2/(1+ka**2)
    loss = material.loss_factor_eta+(resistance+(dashpot or 0.))/(2*PI*hz*inertia)
    # Modes are normalized to unit tip displacement (M_j = M/4), so generalized tip force is F_j = F.
    return ModalBank(hz,np.log(1000)/(PI*hz*loss),inertia,np.sqrt(resistance*AIR_IMPEDANCE/(4*PI)),
                     np.ones((1,len(hz))),("bending",)*len(hz),loss)


def _wood_axes(mat):
    # USDA Wood Handbook, table 5-1, yellow-poplar surrogate: L, R, T.
    if mat.category == "wood":
        return np.array([1., .092, .043]), np.array([.075, .011, .069])
    return np.ones(3), np.full(3, .5/(1+mat.poisson))


def _block_frequencies(mat, dims):
    lengths = np.sort(dims)[::-1]
    moduli, shear = _wood_axes(mat)
    c = mat.wave_speed_m_s
    # Three propagation axes, both polarizations. Rayleigh energy correction
    # includes transverse shear and rotary inertia for thick sections.
    modes = []
    for i, length in enumerate(lengths):
        for j in ((i+1) % 3, (i+2) % 3):
            gyration = lengths[j]/math.sqrt(12)
            shear_index = (i if j == (i+1) % 3 else j)
            for order in range(1, 4):
                wave = (order+.5)*PI/length  # free-free bending roots
                correction = 1 + (wave*gyration)**2*(1+moduli[i]/(5/6*shear[shear_index]))
                modes.append(("bend", wave**2*gyration*c*math.sqrt(moduli[i]/correction)/(2*PI)))
        modes.append(("axial", c*math.sqrt(moduli[i])/(2*length)))
        modes.append(("torsion", c*math.sqrt(shear[i])/(2*length)))
    f0 = min(f for _, f in modes)
    # Finite-size Weyl counting with line, surface and bulk terms. Stratify the
    # unresolved mobility continuum; the 18 quadrature samples are not exact eigenvalues.
    if f0 < AUDIO_BAND_HZ:
        # Smoothly extend the unresolved branch through the short-stock crossover.
        upper = min(AUDIO_BAND_HZ, math.hypot(5800., f0))
        grid = np.linspace(f0, upper, 128)
        q = grid/(c*math.sqrt(float(np.min(shear))))
        count = sum(lengths)*q + sum(lengths*np.roll(lengths, 1))*PI*q**2 + (4*PI/3)*np.prod(lengths)*q**3
        i = np.arange(18)
        quantile = (i + .25 + .5*np.mod((i+1)*math.sqrt(2), 1))/len(i)
        freqs = np.interp(count[0]+quantile*(count[-1]-count[0]), count, grid)
        modes.extend(("weyl", f) for f in freqs)
    return modes


def _plate_scale(mat, thickness):
    return mat.wave_speed_m_s * thickness/math.sqrt(12*(1-mat.poisson**2))


def plate_work_fraction(material, thickness, dashpot):
    """Share of interface power entering a plate in parallel with a contact dashpot."""
    impedance = 8*material.density_kg_m3*thickness*_plate_scale(material,thickness)
    return impedance/(impedance + max(0.,dashpot))


def _plate_is_clamped(geom) -> bool:
    return geom.shape in {"flat_plate", "closed_hollow_box"} and geom.support_boundary in {"fixed_static", "edge_clamped"}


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


def _plate_f(mat, geom, m, n):
    a, b, _ = geom.dims_m
    h = geom.wall_thickness_m or geom.dims_m[2]
    if _plate_is_clamped(geom):
        # Product of clamped trial functions sin(pi*u) sin(order*pi*u).
        # Integrating curvature and slope separately also handles unequal spans.
        def moments(order, span):
            k0, k1 = (order-1)*PI/span, (order+1)*PI/span
            denom = 3 if order == 1 else 2
            return (k0*k0+k1*k1)/denom, (k0**4+k1**4)/denom
        sx, bx = moments(m,a)
        sy, by = moments(n,b)
        axes, shear = _wood_axes(mat)
        cross = mat.poisson*axes[2]+2*shear[2]*(1-mat.poisson**2*axes[2])
        bending = mat.youngs_pa*h**3/(12*(1-mat.poisson**2*axes[2]))
        return math.sqrt(bending*(bx+axes[2]*by+2*cross*sx*sy)/(mat.density_kg_m3*h))/(2*PI)
    if geom.shape in {"closed_hollow_box", "flat_plate"} and mat.category == "wood":
        # Sawn lid/plate with the grain along the first dimension (L-T plane).
        # D11, D22, D12, D66 are orthotropic Kirchhoff bending rigidities (N m).
        axes, shear = _wood_axes(mat)
        d11 = mat.youngs_pa*h**3/(12*(1-mat.poisson**2*axes[2]))
        d22 = axes[2]*d11
        d12 = mat.poisson*d22
        d66 = mat.youngs_pa*shear[2]*h**3/12
        kx, ky = m*PI/a, n*PI/b
        stiffness = d11*kx**4 + 2*(d12+2*d66)*kx**2*ky**2 + d22*ky**4
        shear_correction = 1.
        if geom.shape != "closed_hollow_box":
            shear_correction += h*h*(kx*kx/shear[0]+ky*ky*axes[2]/shear[1])/(12*(5/6))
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
    # Evaluate actual boundary coordinates on [0, 1] so supported/clamped edges vanish identically.
    uv = np.clip(.5 + points[:, :2]/np.asarray(geom.dims_m[:2]), 0., 1.)
    if _plate_is_clamped(geom):
        return (np.sin(PI*uv[:, 0])*np.sin(m*PI*uv[:, 0])
                * np.sin(PI*uv[:, 1])*np.sin(n*PI*uv[:, 1]))
    return np.sin(m*PI*uv[:, 0])*np.sin(n*PI*uv[:, 1])


def _table_modes(mat, geom, max_modes: int = 12):
    # Enumerate a rotation-invariant symmetric index set, sort by frequency,
    # and keep degenerate partners together at the truncation boundary.
    cands = []
    for m in range(1, 6):
        for n in range(1, 6):
            hz = _plate_f(mat, geom, m, n)
            if 0.0 < hz <= AUDIO_BAND_HZ:
                cands.append((hz, min(m, n), max(m, n), m, n))
    cands.sort()
    if len(cands) > max_modes:
        cutoff_hz = cands[max_modes - 1][0]
        cands = [c for c in cands if c[0] <= cutoff_hz * (1.0 + 1.0e-9)]
    for hz, _, _, m, n in cands:
        yield m, n, hz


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
        return a.T @ (quad[:, None]*b)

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


def _rail_resonator(mat, geom, points, table, contact_load, strike_radii, structural_damping_scale: float = 1.0):
    """Coupled Ritz model of a free-edged orthotropic slab on translating rail lines."""
    from numpy.polynomial.legendre import Legendre, leggauss
    from scipy.linalg import block_diag, eigh

    length, width, h = geom.dims_m
    span = geom.rail_spacing_m or length
    swap_xy = (geom.rail_sep_axis == 1) or (geom.rail_spacing_m is not None and span >= length and span < width)
    if swap_xy:
        length, width = width, length
        points = points[:, [1, 0, 2]] if points.shape[1] >= 3 else points[:, [1, 0]]
        geom = replace(
            geom,
            dims_m=(length, width, h),
            fixture_footprint_m=(geom.fixture_footprint_m[1], geom.fixture_footprint_m[0]) if geom.fixture_footprint_m else None,
            fixture_offset_m=(geom.fixture_offset_m[1], geom.fixture_offset_m[0]),
        )
    if span >= length:
        span = min(span, 0.99 * length)
    q, weights = leggauss(24)
    weights = np.outer(weights, weights).ravel()/4
    # The constraints apply only at the two rail lines. Both overhangs
    # and the transverse edges retain free displacement and free slope.
    node_factor = Legendre([-float(span/length)**2]) + Legendre.basis(1)**2
    xb = [node_factor*Legendre.basis(i) for i in range(10)]
    if geom.rail_radius_m:
        # Complete the trial space with finite settlement and rotation at
        # the bearings. The remaining functions vanish on both rail lines.
        xb = [Legendre.basis(0),Legendre.basis(1)] + xb
    yb = [Legendre.basis(i) for i in range(10)]

    def field(dx, dy):
        xx = np.array([p.deriv(dx)(q)*(2/length)**dx for p in xb])
        yy = np.array([p.deriv(dy)(q)*(2/width)**dy for p in yb])
        return np.einsum("ik,jl->klij",xx,yy).reshape(len(weights),-1)

    def gram(a, b):
        return a.T @ (weights[:, None]*b)

    phi, dx, dy, xx, xy, yy = [field(i,j) for i,j in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2))]
    axes, shear = _wood_axes(mat)
    et = axes[2]
    modulus = geom.flexural_modulus_pa or mat.youngs_pa
    d11 = modulus*h**3/(12*(1-mat.poisson**2*et))
    cross = gram(xx,yy)
    area = geom.area_m2
    stiffness = area*(d11*(gram(xx,xx)+et*gram(yy,yy)+mat.poisson*et*(cross+cross.T))
                      + modulus*shear[2]*h**3/3*gram(xy,xy))
    mass = geom.mass_kg
    if geom.rail_radius_m:
        # Finite-depth line bearing under gravity preload. The logarithmic
        # compliance is the integral of the plane-strain half-space response
        # from the Hertz half-width to the opposite face of the board.
        radial_modulus = modulus*axes[1]/(1-mat.poisson**2*axes[1])
        preload = mass*9.81/2
        half_width = math.sqrt(4*preload*geom.rail_radius_m/(PI*radial_modulus*width))
        line_k = PI*width*radial_modulus/(2*math.log1p(4*h/half_width))
        ys = np.array([poly(q) for poly in yb])
        _,w_line = leggauss(len(q))
        bearings = []
        rotations = []
        for u_rail in (-span/length,span/length):
            xs = np.array([poly(u_rail) for poly in xb])
            bearing = np.einsum("i,jk->kij",xs,ys).reshape(len(q),-1)
            bearings.append(bearing)
            slope = np.array([poly.deriv()(u_rail)*2/length for poly in xb])
            rotations.append(np.einsum("i,jk->kij",slope,ys).reshape(len(q),-1))
            stiffness += line_k*bearing.T @ (w_line[:,None]/2*bearing)
    inertia = mass*(gram(phi,phi)+h*h/12*((1+1/(5/6*shear[0]))*gram(dx,dx)
                                           +(1+et/(5/6*shear[1]))*gram(dy,dy)))
    # A flat-ended punch loads a disk with p(r) proportional to
    # 1/sqrt(a^2-r^2). Substitution r=a*sqrt(1-z^2) gives uniform dz.
    offsets = np.zeros((1,2))
    fractions = np.ones(1)
    if contact_load and contact_load[0].shape == "solid_cylinder":
        z, wz = leggauss(4)
        r = contact_load[0].dims_m[0]*np.sqrt(1-((1+z)/2)**2)
        angle = np.arange(16)*2*PI/16
        offsets = (r[:,None,None]*np.column_stack((np.cos(angle),np.sin(angle)))).reshape(-1,2)
        fractions = np.repeat(wz/32,16)
    if strike_radii is not None:
        offsets = offsets[None,:,:]*(strike_radii/contact_load[0].dims_m[0])[:,None,None]
    uv = 2*(points[:,None,:2]+offsets)/[length,width]
    inside = np.all(abs(uv)<=1,axis=2)
    fraction = inside*fractions
    # At a plate edge only the overlapping part of the punch loads the slab.
    total = fraction.sum(axis=1,keepdims=True)
    fraction /= np.where(total>0,total,1.)
    uv = np.clip(uv,-1.,1.)
    pickup = np.einsum("ikp,jkp,kp->kij",[p(uv[:,:,0]) for p in xb],
                       [p(uv[:,:,1]) for p in yb],fraction).reshape(len(points),len(xb)*len(yb))
    mean = weights @ phi
    board_count = len(mean)
    bench = _body_material(table) if table else None
    tm = list(_table_modes(bench,replace(table,shape="flat_plate"))) if table else []
    # Symmetric bending coordinates of a separate baseplate. Both
    # rail lines sample its displacement, averaged over their loaded width.
    has_base = bool(geom.fixture_footprint_m and geom.fixture_thickness_m)
    moving_mass = mass + geom.fixture_mass_kg
    translation = mass*mean
    if has_base:
        steel = resolve_si_material("steel")
        lx,ly = geom.fixture_footprint_m
        gauge = geom.fixture_thickness_m
        base_mass = steel.density_kg_m3*lx*ly*gauge
        rail_mass = max(0.,geom.fixture_mass_kg-base_mass)
        base = BodyGeometrySpec(steel.name,"flat_plate",base_mass,(lx,ly,gauge))
        # Symmetric baseplate families receive the combined reactions of
        # the two rails. Resolve bending wavelengths down to four gauges.
        orders = [(m,n,_plate_f(steel,base,m,n))
                  for m in range(1,1+math.ceil(lx/(2*gauge)),2)
                  for n in range(1,1+math.ceil(ly/(2*gauge)),2)]
        orders = [row for row in orders if row[2]<=AUDIO_BAND_HZ]
        bm,bn,base_f = np.asarray(orders).reshape(-1,3).T
        at_rail = np.cos(PI*bm*span/(2*lx))*np.sinc(bn*width/(2*ly))
        base_mean = np.sinc(bm/2)*np.sinc(bn/2)
        mb = base_mass/4
        cross = np.outer(translation,at_rail)
        base_inertia = mb*np.eye(len(base_f))+(mass+rail_mass)*np.outer(at_rail,at_rail)
        inertia = np.block([[inertia,cross],[cross.T,base_inertia]])
        stiffness = block_diag(stiffness,np.diag(mb*(2*PI*base_f)**2))
        translation = np.r_[translation,base_mass*base_mean+(mass+rail_mass)*at_rail]
        pickup = np.column_stack((pickup,np.broadcast_to(at_rail,(len(points),len(base_f)))))
    support_count = len(translation)
    if tm:
        m,n,f = np.array(tm).T
        tx,ty,_ = table.dims_m
        bx,by = geom.fixture_offset_m
        lx,ly = geom.fixture_footprint_m or (span,width)
        foot = (np.sin(m*PI*(.5+bx/tx))*np.sin(n*PI*(.5+by/ty))
                *np.sinc(m*lx/(2*tx))*np.sinc(n*ly/(2*ty)))
        mt = table.mass_kg/4
        stiffness = block_diag(stiffness,np.diag(mt*(2*PI*f)**2))
        cross = np.outer(translation,foot)
        inertia = np.block([[inertia,cross],[cross.T,mt*np.eye(len(f))+moving_mass*np.outer(foot,foot)]])
        pickup = np.column_stack((pickup,np.broadcast_to(foot,(len(points),len(foot)))))
    eigenvalues, modes = eigh(stiffness,inertia)
    audible = (eigenvalues > 0) & (eigenvalues <= (2*PI*AUDIO_BAND_HZ)**2)
    f = np.sqrt(eigenvalues[audible])/(2*PI)
    modes = modes[:,audible]
    if not f.size:
        return ModalBank(f,f.copy(),f.copy(),f.copy(),np.empty((len(points),0)),(),f.copy(),f.copy())
    # Mass-normalized coordinates give each native oscillator unit generalized
    # inertia. Reciprocal drive and radiation retain the eigenvector's sign.
    drive = pickup @ modes
    k = 2*PI*f/C_AIR
    # Coherent Rayleigh projection toward a one-metre elevated microphone.
    # Use wavelength-adaptive Gauss-Legendre quadrature so high-frequency
    # modes (k*L >> 24) do not suffer spatial aliasing.
    cos_x,cos_y = 1/math.sqrt(3),-1/math.sqrt(3)
    n_qx = max(24, int(math.ceil(float(k.max())*length/PI))+16)
    n_qy = max(24, int(math.ceil(float(k.max())*width/PI))+16)
    qx_r, wx_r = leggauss(n_qx)
    qy_r, wy_r = leggauss(n_qy)
    w_rad = np.outer(wx_r, wy_r).ravel()/4.0
    xx_r = np.array([p(qx_r) for p in xb])
    yy_r = np.array([p(qy_r) for p in yb])
    phi_rad = np.einsum("ik,jl->klij", xx_r, yy_r).reshape(len(w_rad), -1)
    xq, yq = np.meshgrid(qx_r*length/2, qy_r*width/2, indexing="ij")
    ray = (xq*cos_x+yq*cos_y).ravel()
    distance = np.sqrt(1+xq.ravel()**2+yq.ravel()**2-2*ray)
    phase = np.exp(-1j*(distance[:,None]-1)*k)/distance[:,None]
    volume = np.sum(area*w_rad[:,None]*(phi_rad @ modes[:board_count])*phase,axis=0)

    # Project all exposed faces to the same point. A moving surface below
    # the slab has a different delay, and its hidden area does not radiate.
    def aperture(sx,sy,dx,dy,z,shapes):
        def nodes(span):
            return leggauss(max(16, math.ceil(k.max()*span/PI)+12))
        qx,wx = nodes(sx)
        qy,wy = nodes(sy)
        x,y = np.meshgrid(qx*sx/2+dx,qy*sy/2+dy,indexing="ij")
        x,y = x.ravel(),y.ravel()
        dist = np.sqrt((x-cos_x)**2+(y-cos_y)**2+(z-1/math.sqrt(3))**2)
        measure = sx*sy/4*np.outer(wx,wy).ravel()/dist
        basis = shapes(x,y)*measure[:,None]
        return basis.T @ np.exp(-1j*(dist[:,None]-1)*k)

    uniform_board = area*(w_rad @ phase)
    base_share = np.zeros_like(f)
    table_z = -h
    translated_area = uniform_board
    if has_base:
        base_modes = modes[board_count:support_count]
        base_z = -(h+2*(geom.rail_radius_m or 0.))
        table_z = base_z-gauge
        def base_shapes(x,y):
            flex = np.cos(PI*x[:,None]*bm/lx)*np.cos(PI*y[:,None]*bn/ly)
            return np.column_stack((np.ones(len(x)),flex))
        exposed = (aperture(lx,ly,0.,0.,base_z,base_shapes)
                   -aperture(length,width,0.,0.,base_z,base_shapes))
        translated_area = uniform_board+exposed[0]
        volume += np.sum((exposed[1:]+at_rail[:,None]*uniform_board)*base_modes,axis=0)
        base_share = mb*np.sum(base_modes**2,axis=0)
    bench_share = np.zeros_like(f)
    if tm:
        def table_shapes(x,y):
            return (np.sin(PI*((x[:,None]+bx)/tx+.5)*m)
                    *np.sin(PI*((y[:,None]+by)/ty+.5)*n))
        shadow_x,shadow_y = geom.fixture_footprint_m or (length,width)
        bench_aperture = (aperture(tx,ty,-bx,-by,table_z,table_shapes)
                          -aperture(shadow_x,shadow_y,0.,0.,table_z,table_shapes)
                          +foot[:,None]*translated_area)
        volume += np.sum(bench_aperture*modes[support_count:],axis=0)
        bench_share = np.sum((modes[support_count:]**2)*mt,axis=0)
    gain = RHO_AIR*f*volume
    resistance = 2*PI*abs(gain)**2/AIR_IMPEDANCE
    omega = 2*PI*f
    eta_rad = resistance/omega
    eta_struct = mat.loss_factor_eta*(f/250.)**mat.eta_freq_exp
    # Energy flux into the grounded support. Bending waves travel at
    # 2*sqrt(beta*omega). Integrate their incident normal velocity over
    # directions; divide the energy leakage rate by two for amplitude.
    board_share = np.maximum(0.,1-bench_share-base_share)
    beta = math.sqrt(d11*area/mass)
    z_board = 8*mass/area*beta*et**.25
    if has_base:
        beta_base = _plate_scale(steel,gauge)
        z_base = 8*steel.density_kg_m3*gauge*beta_base
        transmission = 4*z_board*z_base/(z_board+z_base)**2
        if geom.rail_radius_m:
            # Each bearing spring terminates in the base's bending-wave
            # impedance. Only relative velocity at the two rail lines can
            # deliver power through them. A nodal rail dissipates no work.
            z_rail = z_base/2
            resistance_rail = z_rail/(1+(omega*z_rail/line_k)**2)
            rail_speed_sq = sum((w_line/2) @ (bearing @ modes[:board_count])**2
                                for bearing in bearings)
            gamma = resistance_rail*rail_speed_sq/2
            # Rotation of the lower face produces tangential motion even
            # at a normal-displacement node. The sticking contact and steel
            # rail act as a spring in series with a shear-wave termination.
            shear_speed = steel.wave_speed_m_s/math.sqrt(2*(1+steel.poisson))
            z_t = steel.density_kg_m3*shear_speed*PI*geom.rail_radius_m**2
            k_t = line_k*2*(1-mat.poisson)/(2-mat.poisson)
            slip_sq = sum((w_line/2) @ ((h/2)*(slope @ modes[:board_count]))**2
                          for slope in rotations)
            gamma += slip_sq*z_t/(2*(1+(omega*z_t/k_t)**2))
        else:
            gamma = board_share*2*np.sqrt(beta*omega)/(PI*span)*transmission
    else:
        gamma = np.zeros_like(f)
    if tm:
        beta_table = _plate_scale(bench,table.dims_m[2])
        eta_t = _wood_axes(bench)[0][2]
        gamma += bench_share*2*np.sqrt(beta_table*omega)/PI*(1/tx+eta_t**.25/ty)
        if has_base:
            z_table = 8*table.mass_kg/table.area_m2*beta_table*eta_t**.25
            # Work on the bench depends on the net normal velocity applied
            # by the steel footprint. Higher opposing lobes largely cancel.
            gamma += z_table*(base_mean @ base_modes)**2/2
    eta_struct = eta_struct + 2*gamma/omega
    eta = eta_struct * float(structural_damping_scale) + eta_rad
    rt = np.log(1000)/(PI*f*eta)
    labels = tuple("rail_bench" if share>.5 else ("baseplate" if bs>.5 else "rail_plate") for share,bs in zip(bench_share,base_share))
    sign = np.where(gain.real<0,-1.,1.)
    return ModalBank(f,rt,np.ones_like(f),abs(gain.real),drive*sign,labels,eta,gain.imag*sign)


def _shell_modes(mat, geom, support):
    r, h, gauge = geom.dims_m
    n = np.arange(2, 7)
    flex = _plate_scale(mat, gauge)/(2*PI*r*r)
    ring = flex*n*(n*n-1)/np.sqrt(n*n+1)
    ring_mass = geom.mass_kg/2
    normal_area_ratio = 1.
    if geom.shape == "thin_bowl_shell" and geom.support_boundary == "free":
        # For a shallow freely moving cap the normal component of rim motion
        # scales as sin(theta). Area-average its squared projection.
        cos_lip = math.cos(2*math.atan(h/r))
        normal_area_ratio = (1-cos_lip)*(2+cos_lip)/3
    if geom.shape == "thin_bowl_shell" and geom.support_boundary != "free":
        # The resting base imposes a displacement node on a spherical cap.
        # Use a quarter wave along the base-to-lip arc. Donnell membrane
        # strain scales with meridional curvature and k_s^2/(k_s^2+k_theta^2).
        cap_radius = (r*r+h*h)/(2*h)
        lip_angle = 2*math.atan(h/r)
        arc = cap_radius*lip_angle
        ks = PI/(2*arc)
        # The same displacement field sets modal inertia and radiating area.
        # Its azimuthal mean square is 1/2. The cap area measure is sin(theta)
        # d(theta) and the normal velocity projection is sin(theta).
        angles = (np.arange(16)+.5)*lip_angle/16
        envelope_sq = np.sin(ks*cap_radius*angles)**2
        ring_mass *= np.average(envelope_sq, weights=np.sin(angles))
        normal_area_ratio = (lip_angle/math.sin(lip_angle)**2
                             * np.mean(np.sin(angles)**3*envelope_sq))
        membrane = mat.wave_speed_m_s/(2*PI*cap_radius) * ks**2/(ks**2+(n/r)**2)
        if geom.support_boundary != "edge_clamped":
            # A resting base can indent locally. The shallow-shell indentation
            # spring, 8 sqrt(D E h)/R, is in series with meridional restraint.
            indentation_k = 8*mat.youngs_pa*gauge**2/(cap_radius*math.sqrt(12*(1-mat.poisson**2)))
            # A gravity-loaded resting contact has finite tangent stiffness,
            # even on a rigid substrate. Use both surface moduli when known.
            modulus = (reduced_modulus(mat, _body_material(support)) if support
                       else mat.contact_modulus_pa/(1-mat.poisson**2))
            hertz = 4/3*modulus*math.sqrt(cap_radius)
            foot_k = 1.5*(hertz**2*geom.mass_kg*9.81)**(1/3)
            modal_k = ring_mass*(2*PI*membrane)**2
            membrane /= np.sqrt(1+modal_k*(1/indentation_k+1/foot_k))
        ring = np.hypot(ring, membrane)
    # First axial half-wave of the Donnell shell, including membrane curvature.
    axial = PI*r/(2*h)
    membrane = mat.wave_speed_m_s/(2*PI*r) * axial**2/(axial**2+n*n)
    axial_family = np.hypot(flex*(axial**2+n*n), membrane)
    return ring, axial_family, ring_mass, normal_area_ratio


def _shear_patch(geom, load):
    # Saint-Venant decay limits the mobilized depth of thick stock to one
    # load radius. Thin facings instead mobilize their entire thickness.
    depth = min(geom.dims_m[2], load.radius_m)
    radius = load.radius_m + depth
    span = min(max(geom.dims_m[:2]), 2*radius)
    return depth, span, min(geom.area_m2, PI*radius**2)


def compile_body_resonator(mat: SIMaterialPrior, geom: BodyGeometrySpec,
                           support_table: BodyGeometrySpec | None = None,
                           strike_points: Sequence[tuple[float, float, float]] | None = None,
                           *, contact_load: tuple[BodyGeometrySpec, SIMaterialPrior] | None = None,
                           resolved_contact=False, strike_radii=None,
                           structural_damping_scale: float = 1.0):
    """Compile modal pressure readout and force pickups at each strike.

    Vessels measure z from their floor. Upright walls use centre-relative
    world (dx, dy, dz), with their foot at dz = -height/2.
    """
    if not math.isfinite(structural_damping_scale) or structural_damping_scale <= 0.0:
        raise ValueError("Invalid structural damping scale")
    if strike_points is None:
        strike_points = [(geom.radius_m, 0., geom.dims_m[1])] if geom.shape in SHELLS else [(0., 0., 0.)]
    points = np.asarray(strike_points, dtype=float).reshape(-1, 3)
    if not np.all(np.isfinite(points)):
        raise ValueError("Nonfinite contact position")
    modes = []
    x, y, z = geom.dims_m
    body_mass = geom.mass_kg
    radiation_area = geom.area_m2
    normal_area_ratio = 1.
    seam_share = 0.0
    _, shear_axes = _wood_axes(mat)
    floor_area = radiation_area
    table_mat = _body_material(support_table) if support_table is not None else None

    def add(label, hz, pickup=1., inertia=None, weight=1., extra_eta=0., area=None, wavenumbers=None):
        if 0 < hz <= AUDIO_BAND_HZ:
            modes.append((label, hz, np.broadcast_to(pickup, (len(points),)), inertia or body_mass/2,
                          weight, extra_eta, area or radiation_area, wavenumbers))

    porous = geom.shape in {"flat_table", "porous_mat"} and mat.porosity_fibrous > .5 and mat.loss_factor_eta > .35
    backed_rubber = (geom.shape in {"flat_plate", "flat_table", "porous_mat", "solid_block", "stair_tread"}
                     and geom.support_boundary in {"table_resting", "fixed_static"}
                     and mat.category == "elastomer"
                     and mat.contact_modulus_pa < 30e6 and contact_load is not None)
    if backed_rubber:
        # Shear deformation and lateral bulging dominate the response
        # of a nearly incompressible layer on a rigid backing.
        shear_speed = math.sqrt(mat.contact_modulus_pa/(2*(1+mat.poisson)*mat.density_kg_m3))
        load, _ = contact_load
        # The bench supports normal stress but permits tangential bulging.
        # Bound the coherent half-wave by the pad edges and by the spreading
        # load footprint (one layer depth beyond each side).
        depth, span, area = _shear_patch(geom, load)
        # A slipping bench supports normal stress. Its zero tangential
        # traction gives the depth profile cosh(k*z)/cosh(k*h).
        # Integrate its squared velocity, using tanh to avoid overflow.
        kh = PI*depth/span
        tangent = math.tanh(kh)
        depth_share = .5*(1-tangent**2 + tangent/kh)
        inertia = mat.density_kg_m3*area*depth*depth_share/4
        add("pad_shear", shear_speed/(2*span), inertia=inertia, area=area)
    elif porous:
        phi = mat.porosity_fibrous
        modal_mass = body_mass/2
        if contact_load and geom.support_boundary == "table_resting":
            load, load_mat = contact_load
            frequencies, modal_mass = _loaded_cushion_modes(mat, geom, load, load_mat)
            radiation_area = min(geom.area_m2, PI*(load.radius_m+z)**2)
        else:
            # Unloaded drained-frame slow waves can vent across the whole pad.
            c_slow = mat.wave_speed_m_s*math.sqrt(1-phi)
            drainage = math.sqrt(z*geom.radius_m)
            frequencies = c_slow*np.sqrt(np.arange(1, 5))/(4*drainage)
        for order, hz in enumerate(frequencies, start=1):
            add("compression", hz, inertia=modal_mass/order, weight=1/order, extra_eta=phi)
    elif geom.shape == "solid_block":
        # For isotropic stock with unknown contact orientation, a standing
        # mode samples mean-square displacement 1/2 and normal polarization
        # 1/3. Orthotropic stock uses the resolved principal-axis families.
        overlap = 1. if mat.category == "wood" else 1/math.sqrt(6)
        if geom.face_indentation and geom.support_boundary == "table_resting":
            # At low frequency the whole stock can heave and rock on its supporting
            # asperities even when the bench envelope has not been measured.
            footprint = min(x, y)
            corner_r = math.sqrt(footprint*mat.surface_roughness_m)
            compliance = (1-mat.poisson**2)/mat.contact_modulus_perp_pa
            if support_table:
                bench = table_mat
                compliance += (1-bench.poisson**2)/(bench.contact_modulus_perp_pa or bench.contact_modulus_pa)
            kh = 4*math.sqrt(corner_r)/(3*compliance)
            stiffness = 4*1.5*kh**(2/3)*(body_mass*9.81/4)**(1/3)
            heave = math.sqrt(stiffness/body_mass)/(2*PI)
            joint_loss = math.sqrt(mat.loss_factor_eta)
            add("support_heave", heave, inertia=body_mass, extra_eta=joint_loss)
            for axis, span in enumerate((x, y)):
                # I about the horizontal centroid axis, driven by a signed moment arm.
                lever = np.clip(points[:,axis]/(span/2), -1., 1.)
                rock = heave*math.sqrt(3/(1+(z/span)**2))
                add("support_rock", rock, lever, inertia=body_mass*(1+(z/span)**2)/3,
                    extra_eta=joint_loss)
        for label, f in _block_frequencies(mat, geom.dims_m):
            taper = 1/(1+(f/5800.)**4) if label == "weyl" else 1.
            add(label, f, pickup=overlap, weight=taper)
    elif geom.shape == "stair_tread":
        shear_speed = mat.wave_speed_m_s/math.sqrt(2*(1+mat.poisson))
        for order in range(1, 5):
            # A tread can flex between its constrained ends as well as
            # carry surface waves. Include shear/rotary inertia for thick stock.
            k = (order+.5)*PI/x
            slenderness = (k*z)**2/12
            correction = math.sqrt(1+slenderness*(1+2*(1+mat.poisson)/(5/6)))
            bend = k*k*z*mat.wave_speed_m_s/(math.sqrt(12)*2*PI*correction)
            add("tread_bend", bend, weight=1/order**2, extra_eta=z/x)
            add("surface_wave", .92*shear_speed*order/(2*x), weight=1/order**2,
                extra_eta=min(1., z/x))
    elif geom.shape in {"wire_rack", "solid_cylinder"}:
        length, diameter = (x, y) if geom.shape == "wire_rack" else (y, 2*x)
        for order in range(1, 5):
            k = (order+.5)*PI/length
            freq = k*k*diameter*mat.wave_speed_m_s/(8*PI*math.sqrt(1+(k*diameter/4)**2))
            add("rod_bend", freq, weight=1/order, extra_eta=.035 if geom.is_static else 0.)
        add("rod_axial", mat.wave_speed_m_s/(2*length))
    elif geom.shape == "closed_hollow_box":
        panel_mass = _lid_modal_mass(mat, geom)
        # Perimeter seam shear samples a strip one panel thickness wide.
        # Refer its loss impedance to panel bending using c_L/c_shear.
        seam_share = min(1., 2*geom.wall_thickness_m*(1/x+1/y))
        joint_eta = mat.loss_factor_eta*seam_share/math.sqrt(shear_axes[-1])
        center = _plate_phi(geom, points, 1, 1)
        coupled_hz, modal_mass = _sealed_lid_modes(mat, geom, panel_mass)
        shares = panel_mass / modal_mass
        lid_idx = 0 if shares[0] >= shares[1] else 1
        for k_c, (hz, inertia) in enumerate(zip(coupled_hz, modal_mass)):
            label = "plate_11" if k_c == lid_idx else "cavity"
            share = float(shares[k_c])
            add(label, hz, center, inertia, weight=share, extra_eta=share*joint_eta)
        orders = [(2,1), (1,2), (2,2), (3,1), (1,3), (3,2), (2,3)]
        if resolved_contact:
            # Include the next symmetric families, which a central point
            # excites even with perfectly aligned bodies.
            orders.extend(((3,3),(1,5),(5,1),(3,5),(5,3),(1,7),(7,1)))
        for m, n in orders:
            add(f"plate_{m}{n}", _plate_f(mat, geom, m, n), _plate_phi(geom, points, m, n),
                _lid_modal_mass(mat, geom, m, n), extra_eta=joint_eta)
        # First lateral rail flexure about the thin axis of each perimeter wall.
        # In-plane braces constrain the half-wave between corners.
        for span in (x, y):
            f_frame = _plate_scale(mat, geom.wall_thickness_m)*(4.73/span)**2/(2*PI)
            rail_mass = mat.density_kg_m3*span*z*geom.wall_thickness_m/2
            add("frame", f_frame, 1-center, rail_mass, extra_eta=.04)
    elif geom.shape in SHELLS:
        r, height, gauge = geom.dims_m
        ring, axial, ring_mass, normal_area_ratio = _shell_modes(mat, geom, support_table)
        r_norm = np.linalg.norm(points[:, :2], axis=1)/r
        z_norm = np.abs(points[:, 2])/height
        floor = (r_norm < .45) & (z_norm < .35)
        exposed_wall = geom.shape == "open_cyl_vessel" and geom.support_boundary != "nested_in_vessel"
        for order, (fr, fa) in enumerate(zip(ring, axial), start=2):
            # Magnitude envelope of the degenerate sin/cos circumferential pair;
            # centered axisymmetric floor loads have zero projection onto n >= 2.
            shell = np.where(floor, .65*np.minimum(r_norm, 1.)**2, 1.)
            # A circumferential half-wave occupies a fraction 2/n of
            # the lowest mode's rim. The pressure readout already includes
            # the participating area and the modal velocity.
            coherence = 2/order if resolved_contact and not (contact_load and contact_load[0].shape in SHELLS) else (2/order)**3
            wall_area = radiation_area
            inertia = ring_mass
            if exposed_wall:
                # Integral of the squared standing-wave velocity on the wall:
                # azimuthal and base-to-lip half-wave averages are both 1/2.
                # The inextensional ring carries tangential velocity v_r/n.
                wall_area = 2*PI*r*height/4
                inertia = mat.density_kg_m3*gauge*wall_area*(1+1/order**2)
                # A coherent lobe spans pi*r/n along the circumference.
                coherence = 2/order
            bend = _plate_scale(mat, gauge)/(2*PI*r*r)*((PI*r/(2*height))**2+order**2)
            add("shell", fr, shell, inertia=inertia, weight=coherence, area=wall_area)
            add("axial_shell", fa, shell*math.sqrt(bend/fa), weight=.5*coherence, area=wall_area)
        if geom.shape == "thin_bowl_shell":
            # Lowest axisymmetric cap mode with meridional curvature and bending.
            curvature = 2*height/(r*r+height*height)
            breath = mat.wave_speed_m_s*curvature/(2*PI*math.sqrt(1-mat.poisson**2))
            add("axisymmetric", math.hypot(breath, _plate_scale(mat, gauge)/r**2), weight=gauge/r)
        if geom.shape == "open_cyl_vessel":
            floor_r = geom.floor_radius_m or r
            floor_area = PI*floor_r**2
            floor_r_norm = np.linalg.norm(points[:, :2], axis=1)/floor_r
            floor_mass = mat.density_kg_m3 * floor_area*geom.wall_thickness_m/3
            # Circular plate dimensionless eigenvalues for the first simply
            # supported axisymmetric and nonaxisymmetric floor families.
            floor_deflection = np.maximum(0., 1-floor_r_norm**2)*floor
            for eigenvalue, participation in ((4.98, floor_deflection),
                                              (13.94, floor_deflection*np.minimum(floor_r_norm, 1.)*3*math.sqrt(3)/2)):
                add("floor", eigenvalue*_plate_scale(mat, geom.wall_thickness_m)/(2*PI*floor_r**2),
                    participation, floor_mass, weight=(4.98/eigenvalue)**2, area=floor_area)
            if geom.support_boundary == "table_resting":
                # The axisymmetric longitudinal quarter-wave strains the wall at
                # its foot. Poisson contraction converts axial to radial motion.
                k_axial = PI/(2*height)
                radial = mat.poisson*r*k_axial
                add("wall_junction", mat.wave_speed_m_s*k_axial/(2*PI),
                    floor_deflection, inertia=mat.density_kg_m3*PI*r*gauge*height,
                    area=2*PI*r*height*radial**2/2)
            add("air_column", C_AIR/(4*(height+.61*r)), floor.astype(float), RHO_AIR*PI*r*r*(height+.61*r)/2)
    elif geom.shape == "solid_sphere":
        cs = mat.wave_speed_m_s/math.sqrt(2*(1+mat.poisson))
        for order in range(2, 6):
            add("spheroidal", cs*math.sqrt((order-1)*(order+2))/(2*PI*x), weight=1/order)
    elif geom.support_boundary == "rail_supported" and resolved_contact and geom.shape in {"flat_plate", "flat_table"}:
        return _rail_resonator(mat, geom, points, support_table, contact_load, strike_radii,
                               structural_damping_scale=structural_damping_scale)
    elif geom.shape == "fixed_wall":
        return _wall_resonator(mat, geom, points, support_table, structural_damping_scale)
    elif geom.shape == "flat_plate":
        # Plate bending mobility is concentrated in the lowest spatial orders.
        # Apply the point load with its actual sign at each strike coordinate.
        for m,n,hz in _table_modes(mat, geom):
            add("plate", hz, _plate_phi(geom, points, m, n), inertia=_plate_modal_mass(geom, body_mass, m, n),
                weight=1. if resolved_contact else 1/(m*n)**2, area=geom.area_m2/(m*n))
    else:
        for m, n, hz in _table_modes(mat, geom):
            add("plate", hz, inertia=body_mass/4, wavenumbers=(m*PI/x, n*PI/y))

    if (support_table and geom.support_boundary == "table_resting"
            and geom.shape in {"solid_sphere", "solid_block", "thin_bowl_shell"} and not backed_rubber):
        table_modal_mass = support_table.mass_kg/4
        coupling = body_mass/(body_mass+table_modal_mass)
        if geom.shape == "thin_bowl_shell":
            # A cap transfers normal work to its base over a narrow foot ring.
            coupling *= min(1., 2*geom.dims_m[2]/geom.radius_m)
        if mat != table_mat:
            # Transmitted work across a dissimilar stock/bench interface.
            z1 = mat.density_kg_m3*mat.wave_speed_m_s
            z2 = table_mat.density_kg_m3*table_mat.wave_speed_m_s
            coupling *= 4*z1*z2/(z1+z2)**2
        length, width, thickness = support_table.dims_m
        edge_share = min(1., 2*thickness*(1/length+1/width))
        # The edge joint is loaded in shear by flexure in the grain direction.
        shear_ratio = _wood_axes(table_mat)[1][0]
        edge_loss = edge_share*math.sqrt(table_mat.loss_factor_eta/shear_ratio)
        for m, n, f in _table_modes(table_mat, support_table):
            # The coupled receiver radiates from a tabletop lobe. Average
            # the mode shape over the block's contact face.
            foot = np.prod(np.sinc(np.array([m*x, n*y])/(2*np.array(support_table.dims_m[:2]))))
            if geom.shape == "solid_sphere":
                # Tangential impulse of a rolling solid sphere, I=2mR^2/5,
                # is limited by both contact friction and tangential inertia.
                foot *= min(mat.mu_dynamic, 2/7)
            add("table", f, inertia=table_modal_mass, weight=math.sqrt(coupling),
                # RMS of sin(m*pi*x/L) sin(n*pi*y/W) for an unknown
                # tabletop location. One point cannot excite every antinode.
                pickup=.5*foot, extra_eta=edge_loss, area=support_table.area_m2/(4*m*n))

    modes.sort(key=lambda row: row[1])
    labels = tuple(row[0] for row in modes)
    f = np.array([row[1] for row in modes], dtype=float)
    mass = np.array([row[3] for row in modes], dtype=float)
    weights = np.array([row[4] for row in modes], dtype=float)
    if geom.shape in {"solid_block", "flat_plate", "stair_tread", "wire_rack"} and f.size:
        # Local mobility weakens above the first transverse transit band.
        corner = mat.wave_speed_m_s/(2*max(geom.dims_m)*math.sqrt(2*(1+mat.poisson)))
        if "support_heave" in labels and not resolved_contact:
            shear_band = mat.wave_speed_m_s*math.sqrt(min(_wood_axes(mat)[1]))/(2*PI*max(geom.dims_m))
            corner = math.hypot(heave, shear_band)
        weights /= 1+(f/corner)**2
    weights /= max(weights.sum(), 1.)
    phi = np.array([row[2] for row in modes], dtype=float).T.reshape(len(points), len(modes)) if modes else np.empty((len(points), 0))
    # For impulse J <= 2*m_red*v, sum(pickup^2/m_mode) <= 1/(4*m_body)
    # bounds the two banks' total kinetic energy by the incoming relative energy.
    local_mass = _participating_mass(mat, geom, contact_load[0]) if contact_load else body_mass
    if geom.is_static and contact_load:
        local_mass = max(local_mass, contact_load[0].mass_kg)
    pickup = phi * .5*np.sqrt(weights*mass/local_mass) if modes else phi
    areas = np.array([row[6] for row in modes], dtype=float)
    ka = 2*PI*f*np.sqrt(areas/PI)/C_AIR
    sigma = ka**2/(1+ka**2)
    # Patch coherence decreases with modal order. Energy weights sum to unity.
    # An impermeable backing returns pore flow to the radiating face.
    velocity_fraction = 1. if porous and geom.support_boundary == "table_resting" else 1-mat.porosity_fibrous
    resistance = AIR_IMPEDANCE*areas*sigma*weights*velocity_fraction**2
    base_motion = np.isin(labels, ("support_heave","support_rock"))
    resistance[base_motion] = AIR_IMPEDANCE*areas[base_motion]*sigma[base_motion]*velocity_fraction**2
    if geom.shape == "flat_plate" and not backed_rubber:
        # Each lobe radiates across its area. The excitation weights have
        # already partitioned the impulse between the modes.
        resistance = AIR_IMPEDANCE*areas*sigma*velocity_fraction**2
    tabletop = np.asarray(labels, dtype=str) == "table"
    # A receiving plate lobe has its own radiation resistance derived purely from table_mat.
    if np.any(tabletop) and table_mat is not None:
        vf_table = 1. - table_mat.porosity_fibrous
        resistance[tabletop] = AIR_IMPEDANCE*areas[tabletop]*sigma[tabletop]*vf_table**2
    mouth = np.asarray(labels, dtype=str) == "air_column"
    if np.any(mouth):
        # A bottom piston accelerates the column across its actual floor disk area.
        floor_stock = mat.density_kg_m3*floor_area*geom.wall_thickness_m
        piston_mass = 4/3*floor_stock
        if geom.support_boundary == "table_resting":
            # Axial displacement falling linearly from base to rim has
            # mean-square participation 1/3. Backing motion is local to the foot.
            piston_mass += max(0., geom.mass_kg-floor_stock)/3
            if support_table:
                depth = min(support_table.dims_m[2], math.sqrt(floor_area/PI))
                piston_mass += table_mat.density_kg_m3*floor_area*depth/3
            floor_modes = np.asarray(labels) == "floor"
            pickup[:, floor_modes] *= np.sqrt(mass[floor_modes]/(mass[floor_modes]+piston_mass))
        piston = 4*mass[mouth]/(PI*(piston_mass+2*mass[mouth]))
        if geom.support_boundary == "table_resting":
            # The 4/3 floor inertance is referred to mean disk velocity
            # (mean square = 1/3, squared mean = 1/4). Continuity transfers
            # this velocity to the larger mouth through their area ratio.
            piston *= floor_area/(PI*x*x)
        pickup[:, mouth] = phi[:, mouth]*np.minimum(piston, .5*np.sqrt(weights[mouth]*mass[mouth]/local_mass))
    # Full unflanged mouth, low-ka monopole resistance rho*c*A*(ka)^2/4.
    resistance[mouth] = AIR_IMPEDANCE*radiation_area*ka[mouth]**2/(4+ka[mouth]**2)
    if normal_area_ratio != 1.:
        resistance[np.isin(labels, ("shell", "axial_shell"))] *= normal_area_ratio
    if geom.shape == "open_cyl_vessel":
        # Mean of the parabolic floor deflection across the disk reduces effective radiating area by 1/2.
        floor_modes = np.asarray(labels, dtype=str) == "floor"
        resistance[floor_modes] *= .25
        if geom.support_boundary == "table_resting" and np.any(floor_modes):
            # The floor and wall share the lowest axisymmetric coordinate.
            # Its rim slope is 2/R. Wall motion z*exp(-z/L) per unit
            # rotation has squared integral L^3/4 on a tall shell.
            length = math.sqrt(x*z)/(3*(1-mat.poisson**2))**.25
            h = 2*y/length
            integral = length**3/4 * (1-math.exp(-h)*(1+h+h*h/2))
            side_area = 2*PI*x*(2/floor_r)**2*integral
            j = np.flatnonzero(floor_modes)[0]
            resistance[j] += AIR_IMPEDANCE*side_area*sigma[j]*weights[j]
    # True hemispherical radiation resistance includes image-source interference (1 + sinc(4*f*H/c))
    # for wall radiation above a rigid table; solid-angle focusing (4pi -> 2pi) enters pressure gain separately.
    resistance_power = resistance.copy()
    if geom.shape == "open_cyl_vessel" and geom.support_boundary == "table_resting":
        wall = np.isin(labels, ("shell", "axial_shell", "wall_junction", "air_column", "floor"))
        resistance_power[wall] *= np.maximum(0.0, 1.0 + np.sinc(4.0 * f[wall] * geom.dims_m[1] / C_AIR))

    # Separate structural loss from radiation loss; table modes use table_mat purely (order-invariant!).
    eta_struct = mat.loss_factor_eta*(np.maximum(f, 1.)/250.)**mat.eta_freq_exp + np.array([row[5] for row in modes], dtype=float)
    if np.any(tabletop) and table_mat is not None:
        eta_struct[tabletop] = (
            table_mat.loss_factor_eta*(np.maximum(f[tabletop], 1.)/250.)**table_mat.eta_freq_exp
            + np.array([row[5] for row in modes], dtype=float)[tabletop]
            + table_mat.loss_factor_eta + .004
        )
    non_table = ~tabletop
    if geom.shape == "open_cyl_vessel" and geom.support_boundary == "table_resting":
        # Base contact samples the bending boundary layer of the upright wall.
        edge_length = math.sqrt(x*z)/(3*(1-mat.poisson**2))**.25
        base_share = min(1., edge_length/y)
        eta_struct[non_table] += base_share*math.sqrt(2*mat.loss_factor_eta)
        if table_mat is not None:
            eta_struct[non_table] += base_share*table_mat.loss_factor_eta

    elif geom.support_boundary in {"table_resting", "edge_clamped"}:
        eta_struct[non_table] += mat.loss_factor_eta + .004
    if geom.support_boundary in {"fixed_static", "wire_rack", "rail_supported"} and geom.shape not in SHELLS:
        eta_struct[non_table] += min(.15, geom.dims_m[2]/max(geom.dims_m))
    if geom.shape == "thin_bowl_shell" and mat.category in {"ceramic", "glass"}:
        joint_loss = {"table_resting": .025, "wire_rack": .014, "fixed_static": .025}.get(geom.support_boundary, 0.)
        if joint_loss:
            # Flexural strain near the foot occupies a boundary layer of width sqrt(R*h).
            eta_struct[non_table] += joint_loss + math.sqrt(mat.loss_factor_eta*geom.dims_m[2]/geom.radius_m)
    if geom.shape == "closed_hollow_box" and not backed_rubber:
        # Flexural work cycles across four glued edges; account for the returning bending wave.
        eta_struct[non_table] += 2*seam_share*math.sqrt(2*mat.loss_factor_eta/shear_axes[-1])

    # Scale ONLY structural loss on non-table, non-air-column modes before combining with radiation loss.
    structural_mask = ~np.isin(labels, ("table", "air_column"))
    if geom.support_boundary != "free":
        eta_struct[structural_mask] *= structural_damping_scale
    if geom.shape == "open_cyl_vessel" and geom.support_boundary == "table_resting":
        eta_struct[non_table] += base_share*geom.mount_damping_ns_m/(2*PI*f[non_table]*mass[non_table])
    eta_rad = np.divide(resistance_power, 2*PI*f*mass, out=np.zeros_like(f), where=(f > 0) & (mass > 0))
    eta = eta_struct + eta_rad
    rt = np.log(1000.)/(PI*eta*f) if len(f) else np.zeros(0, dtype=float)
    if geom.support_boundary == "nested_in_vessel" or (contact_load and contact_load[0].support_boundary == "nested_in_vessel"):
        # Leakage into air and rim support bounds the free shell lifetime.
        rt = np.minimum(rt, .26)
    if porous:
        # Enforce the measured-amplitude pole Q as well as the loss-factor bound.
        eta = np.maximum(eta, 1/2.2)
        rt = np.minimum(np.log(1000.)/(PI*eta*f), .018)
    if np.any(mouth):
        # Plane-wave boundary-layer attenuation in a circular tube (dry air at
        # room temperature), plus power carried away through its open end.
        omega = 2*PI*f[mouth]
        viscothermal_rate = np.sqrt(1.5e-5*omega/2)/x*(1+.4/math.sqrt(.71))
        rate = viscothermal_rate + resistance[mouth]/(2*mass[mouth])
        rt[mouth] = np.log(1000.)/rate
    # Keep total loss_eta strictly consistent with final rt60_s across every mode.
    if len(f):
        eta = np.log(1000.)/(PI*f*rt)
    # A modal radiator cannot emit more power than is lost by that oscillator.
    damping = 2*mass*np.log(1000.)/rt if len(f) else np.zeros(0, dtype=float)
    resistance_bounded = np.minimum(resistance_power, damping)
    pressure_norm = max(1., float(np.sum(np.divide(resistance_bounded, damping, out=np.zeros_like(damping), where=damping > 0))))
    gain = np.sqrt(AIR_IMPEDANCE/(4*PI)*resistance_bounded/pressure_norm)
    if np.any(tabletop) and support_table is not None:
        # Solid-angle focusing into upper hemisphere (2*pi) at high ka; total radiated power stays bounded.
        ka_table = 2*PI*f[tabletop]*support_table.radius_m/C_AIR
        gain[tabletop] *= np.sqrt(1. + ka_table**2/(1.+ka_table**2))
    if geom.shape == "open_cyl_vessel" and geom.support_boundary == "table_resting":
        # Upper-hemisphere solid-angle focusing factor (sqrt(2) for 2*pi vs 4*pi);
        # interference factor (1 + sinc(4*f*H/c)) is already inside resistance_bounded!
        wall = np.isin(labels, ("shell", "axial_shell", "wall_junction", "air_column", "floor"))
        gain[wall] *= math.sqrt(2.0)
    wavevectors = (np.array([row[7] or (0., 0.) for row in modes])
                   if any(row[7] is not None for row in modes) else None)
    return ModalBank(f, rt, mass, gain, pickup, labels, eta, plate_wavenumbers=wavevectors)


@dataclass(frozen=True)
class ImpactEvent:
    time_s: float
    v_impact_m_s: float
    point_b: tuple[float, float, float] = (0., 0., 0.)
    energy_j: float | None = None
    point_a: tuple[float, float, float] | None = None
    a_on_support: bool = False
    contact_kd: float | None = None
    measured_load: tuple[float,float,float] | None = None
    load_intervals: tuple[tuple[float,float,float,float], ...] = ()


class VolumeRadiator(NamedTuple):
    frequency_hz: float
    rt60_s: float
    pressure_per_n: float
    vent_time_s: float = 0.0
    puff_pa_per_n: float = 0.
    breath_band_hz: tuple[float, float] = (0., 0.)
    coherent_bandwidth_hz: float = math.inf


@dataclass(frozen=True)
class CompiledContact:
    time_s: float
    velocity_m_s: float
    mass_eff_kg: float
    law: ContactLaw
    cutoff_hz: float
    direct_pa_per_n_s: float    # pressure per (N/s)
    texture_pa_per_n: float
    puff_pa_per_n: float
    volume_radiators: tuple[VolumeRadiator, ...]
    skin_pa_per_n: float = 0.
    panel_fronts: tuple[tuple[float,float,float], ...] = ()
    measured_load: tuple[float,float,float] | None = None
    load_intervals: tuple[tuple[float,float,float,float], ...] = ()
    engaged_radius_m: float = 0.
    slab_contact_shape: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class CompiledImpactPlan:
    body_a: ModalBank
    body_b: ModalBank
    contacts: tuple[CompiledContact, ...]
    acoustic_transit_s: float
    resolved_contact: bool = False
    punch_mass_kg: float = 0.
    enclosure_work_j: tuple[float, ...] = ()


def _participating_mass(mat, geom, other):
    if geom.shape == "closed_hollow_box":
        return _lid_modal_mass(mat, geom)
    if geom.shape == "porous_mat":
        footprint = min(geom.area_m2, other.area_m2)
        return min(geom.mass_kg, mat.density_kg_m3*footprint*geom.dims_m[2])
    return geom.mass_kg/2 if geom.shape in SHELLS else geom.mass_kg


def _surface_compliance(mat, geom, point, tau, resolved):
    if geom.shape == "thin_bowl_shell" and geom.support_boundary != "nested_in_vessel":
        # A shallow cap deflects under a local transverse force. Opposed
        # conformal shells are handled separately from a point on dishware.
        r, h, gauge = geom.dims_m
        curvature_radius = (r*r+h*h)/(2*h)
        bending = mat.youngs_pa*gauge**3/(12*(1-mat.poisson**2))
        # A short pulse launches a bending wave before the entire cap can
        # deflect. Infinite-plate driving-point impedance is 8 sqrt(D rho h).
        spring = 8*math.sqrt(bending*mat.youngs_pa*gauge)/curvature_radius
        impedance = 8*math.sqrt(bending*mat.density_kg_m3*gauge)
        return 1/(spring + impedance*2*PI/tau) if resolved else 1/spring
    if geom.shape != "closed_hollow_box":
        return 0.
    phi = _plate_phi(geom, np.asarray([point]), 1, 1)[0]
    mass = _lid_modal_mass(mat, geom)
    # Positive dynamic receptance at the pulse bandwidth (Laplace s=2pi/tau).
    hz, inertia = _sealed_lid_modes(mat, geom, mass)
    return float(phi**2 * np.sum(1/(inertia*((2*PI*hz)**2+(2*PI/tau)**2))))


def _volume_radiators(mat, geom, other, local_mass, bank, event_index, patch, other_mat=None):
    # Baffled surface pressure at 1 m is rho_air * dU/dt /(2*pi).
    # Drive each moving area through its own force-to-acceleration transfer.
    if geom.shape == "closed_hollow_box":
        ports = []
        pickup = bank.per_event_pickup_gains[event_index]
        area = _plate_area_mean(geom, 1, 1)*geom.area_m2
        # Project BOTH coupled lid-cavity eigenvectors onto the lid's volume velocity.
        for j, label in enumerate(bank.labels):
            if label in {"plate_11", "cavity"}:
                ports.append((j, area, max(geom.dims_m[:2])))
            elif label in {"plate_31", "plate_13"}:
                mean = _plate_area_mean(geom, int(label[-2]), int(label[-1]))
                ports.append((j, geom.area_m2*mean, max(geom.dims_m[:2])/3))
            elif label == "frame":
                rail_area = 2*bank.mass_kg[j]/(mat.density_kg_m3*geom.wall_thickness_m)
                ports.append((j, 2*rail_area/PI, max(geom.dims_m[2], rail_area/geom.dims_m[2])))
        # At each modal frequency the baffled volume source has radiation
        # resistance rho*(omega*A)^2/(2*pi*c). Cauchy-Schwarz bounds the
        # coherent pressure sum by the modes' combined dissipated power
        # when sum(R_rad / R_loss) <= 1, including coincident frame modes.
        resistance_ratio = 0.
        for j, area, _ in ports:
            omega = 2*PI*bank.frequency_hz[j]
            loss = 2*math.log(1000)*bank.mass_kg[j]/bank.rt60_s[j]
            resistance_ratio += RHO_AIR*(omega*area)**2/(2*PI*C_AIR*loss)
        scale = 1/math.sqrt(max(1., resistance_ratio))
        return [VolumeRadiator(bank.frequency_hz[j], bank.rt60_s[j],
                               RHO_AIR*(pickup[j]*area/bank.mass_kg[j])/(2*PI)*scale,
                               coherent_bandwidth_hz=min(3.5*bank.frequency_hz[j], C_AIR/(2*span)))
                for j, area, span in ports if pickup[j]*area != 0.]
    elif "pad_shear" in bank.labels:
        # Normal stress is reacted by the backing. Poisson expansion drives
        # shear at the exposed perimeter. Its projected area scales as h/r.
        j = bank.labels.index("pad_shear")
        depth, _, area = _shear_patch(geom, other)
        patch_share = min(1., patch/math.sqrt(area/PI))
        moving_area = (4/PI**2)*area*np.sinc(patch_share/2)**2
        aspect = depth/math.sqrt(area/PI)
        bulge = mat.poisson*aspect/math.hypot(1., aspect)
        pressure = RHO_AIR*moving_area*bulge/(2*PI*bank.mass_kg[j])
        freq = bank.frequency_hz[j]
        return [VolumeRadiator(freq, bank.rt60_s[j], pressure, coherent_bandwidth_hz=3.5*freq)]
    elif "compression" in bank.labels:
        # Air exits through the pores and the solid fraction sweeps the boundary
        # layer. On an impermeable support both contribute to normal volume flow.
        area = min(geom.area_m2, other.area_m2)
        # For a backed, linearly compressed layer the generalized frame
        # inertia is integral rho*(z/h)^2 dV. Pore volume exhaust is spread over
        # a through-depth transit of the drained frame.
        frame_mass = local_mass/3
        # Under the load the air must also escape radially. The area mean of
        # the squared distance to a disk's perimeter is R^2/6.
        path = math.sqrt(geom.dims_m[2]**2 + area/(6*PI))
        phi = mat.porosity_fibrous
        # Isotropic rigid-inclusion tortuosity estimate (1+phi)/(2*phi)
        # lengthens the open-pore path through the frame.
        fast_speed = mat.wave_speed_m_s*math.sqrt(2*phi/(1+phi)) if phi > 0.0 else 0.0
        slow_speed = fast_speed*math.sqrt(max(0.0, 1.0 - phi))
        if slow_speed > 0.0:
            vent_time = path/slow_speed
            # Fast and drained traversal rates bound the spectrum of exposed
            # pore jets. Loss at their geometric-mean frequency feeds the breath.
            band = (slow_speed/(2*PI*geom.dims_m[2]), fast_speed/(2*PI*geom.dims_m[2]))
            loss = mat.loss_factor_eta*(math.sqrt(band[0]*band[1])/250.)**mat.eta_freq_exp
        else:
            # Zero-frame-fraction limit (phi -> 1) or zero porosity: no drained pore-frame breath.
            vent_time = 0.0
            band = (0.0, 0.0)
            loss = 0.0
        pressure = RHO_AIR*area/(2*PI*frame_mass)
        if geom.is_static:
            # A backed layer shares normal displacement with the incident body's skin.
            load_mat = other_mat if other_mat is not None else _body_material(other)
            c_layer = geom.dims_m[2]*(1-mat.poisson**2)/mat.contact_modulus_pa
            c_load = 2*other.radius_m*(1-load_mat.poisson**2)/load_mat.contact_modulus_pa
            # Only the loaded footprint accelerates coherently at the contact
            # bandwidth. Refer the impactor's areal inertia to that footprint.
            area_fraction = min(1., PI*patch**2/area)
            driving_mass = frame_mass + other.mass_kg*area_fraction
            pressure *= frame_mass/driving_mass * c_layer/(c_layer+c_load)
        breath_p = pressure*(1-phi)*math.sqrt(phi*loss) if (slow_speed > 0.0 and phi < 1.0) else 0.0
        return [VolumeRadiator(bank.frequency_hz[0], bank.rt60_s[0], pressure, vent_time,
                               breath_p, band)]
    return []


def _displaced_volume_per_kg(geom, material):
    if geom.is_static:
        return 0.
    x, y, z = geom.dims_m
    share = 1.
    if geom.shape == "solid_sphere":
        volume = 4*PI*x**3/3
    elif geom.shape == "solid_cylinder":
        volume = PI*x*x*y
    elif geom.shape == "wire_rack":
        volume = PI*(y/2)**2*x
    elif geom.shape == "closed_hollow_box":
        # Sum disjoint pairs of wall slabs, including the solid limit. Avoid
        # subtracting nearly equal outer and inner volumes for very thin walls.
        dx, dy, dz = (min(side, 2*geom.wall_thickness_m) for side in (x, y, z))
        walls = dx*y*z + (x-dx)*dy*z + (x-dx)*(y-dy)*dz
        volume = min(walls, geom.mass_kg/material.density_kg_m3)
    elif geom.shape in SHELLS:
        # The cavity is open to air. Use solid wall and floor displacement.
        share = min(1., z/x)
        volume = (PI*(x*x+y*y)*z if geom.shape == "thin_bowl_shell" else
                  PI*(geom.floor_radius_m or x)**2*geom.wall_thickness_m + 2*PI*x*y*z)
    else:
        volume = x*y*z
    specific = volume/geom.mass_kg if volume > 0 and geom.mass_kg > 0 else 1/material.density_kg_m3
    return math.sqrt(share)*specific


def _dipole_cross_integral(alpha: float) -> float:
    """Broadband pulse-averaged spherical dipole cross-term (1/3) * exp(-0.3 * alpha^2).

    Matches the exact leading quadrupole expansion (1/3 - alpha^2/10) as alpha -> 0
    for equal-and-opposite colliding dipoles, and decays smoothly to the incoherent
    limit 0 for large center separation without monochromatic standing-wave peaks.
    """
    a = float(alpha)
    return (1.0 / 3.0) * math.exp(-0.3 * a * a)


def compile_two_body_impact_plan(mat_a, mat_b, geom_a, geom_b, events: Sequence[ImpactEvent],
                                 support_table=None, contact_kd=None, *, pair_contact_radius_m=None, resolved_geometry=False,
                                 pair_damping_scale=None):
    if pair_damping_scale is not None:
        if not math.isfinite(pair_damping_scale) or pair_damping_scale <= 0.0:
            raise ValueError("Invalid interface damping scale")
    damping_scale = 1.0 if pair_damping_scale is None else float(pair_damping_scale)
    resolved = pair_contact_radius_m is not None or resolved_geometry
    contacts = []
    raw_events = [ev for ev in events if ev.energy_j != 0]
    ma = _participating_mass(mat_a, geom_a, geom_b)
    mb = _participating_mass(mat_b, geom_b, geom_a)
    inv_mass = (0. if geom_a.is_static else 1/ma) + (0. if geom_b.is_static else 1/mb)
    if inv_mass <= 0 and raw_events:
        raise ValueError("Two fixed bodies have no impact degree of freedom")
    reduced_mass = 1/inv_mass if inv_mass else None

    # Validate event times/energies and coalesce coincident same-port impulses into a
    # single generalized drive conserving total work (preventing N^2 coherent energy blowup).
    events = []
    for ev in raw_events:
        if not math.isfinite(ev.time_s) or ev.time_s < 0:
            raise ValueError("Invalid strike time")
        if ev.energy_j is not None and (not math.isfinite(ev.energy_j) or ev.energy_j < 0):
            raise ValueError("Invalid impact energy")
        if not math.isfinite(ev.v_impact_m_s):
            raise ValueError("Invalid sampled impact speed")
        merged = False
        ev_sample = int(math.floor(ev.time_s * 48000.0))
        for k_prev, prev in enumerate(events):
            if (int(math.floor(prev.time_s * 48000.0)) == ev_sample
                    and abs(ev.time_s - prev.time_s) <= 1.0e-6
                    and prev.point_a == ev.point_a and prev.point_b == ev.point_b
                    and prev.a_on_support == ev.a_on_support and prev.contact_kd == ev.contact_kd
                    and prev.measured_load == ev.measured_load and prev.load_intervals == ev.load_intervals):
                e_prev = prev.energy_j if prev.energy_j is not None else 0.5 * reduced_mass * prev.v_impact_m_s**2
                e_curr = ev.energy_j if ev.energy_j is not None else 0.5 * reduced_mass * ev.v_impact_m_s**2
                e_tot = e_prev + e_curr
                v_tot = math.sqrt(2.0 * e_tot / reduced_mass) if (reduced_mass and e_tot > 0.0) else max(prev.v_impact_m_s, ev.v_impact_m_s)
                events[k_prev] = replace(prev, energy_j=e_tot, v_impact_m_s=v_tot)
                merged = True
                break
        if not merged:
            events.append(ev)

    roughness = math.hypot(mat_a.surface_roughness_m, mat_b.surface_roughness_m)
    pore = max(mat_a.porosity_fibrous, mat_b.porosity_fibrous)
    dipole_radii = [(3*np.prod(g.dims_m)/(4*PI))**(1/3) if g.shape == "solid_block"
                    else g.radius_m for g in (geom_a, geom_b)]
    transit = 2*max((r for r, g in zip(dipole_radii, (geom_a, geom_b)) if not g.is_static),default=0.)/C_AIR
    rail_punch = (resolved and geom_b.support_boundary == "rail_supported"
                  and geom_b.shape in {"flat_plate", "flat_table"}
                  and geom_a.shape == "solid_cylinder")
    if rail_punch:
        # The supported slab's velocity field is already represented by its
        # bending and bench modes. Only the free punch has rigid dipole motion.
        transit = geom_a.dims_m[1]/C_AIR
    default_point_a = (geom_a.radius_m, 0., geom_a.dims_m[1]) if geom_a.shape in SHELLS else (0., 0., 0.)
    points_a = [ev.point_a if ev.point_a is not None else default_point_a for ev in events]
    points_b = [ev.point_b for ev in events]
    banks = []
    for mat, geom, points, load in (
        (mat_a, geom_a, points_a, (geom_b, mat_b)), (mat_b, geom_b, points_b, (geom_a, mat_a))
    ):
        strike_radii = None
        if rail_punch and geom is geom_b and events:
            held = [any(start <= 0 < start + duration and force > 0
                        for start, duration, force, _ in ev.load_intervals) for ev in events]
            if any(held):
                pair_r = pair_contact_radius_m or _contact_radius(geom_a, geom_b)
                inverse = ((1-mat_a.poisson**2)/mat_a.contact_modulus_pa
                           +(1-mat_b.poisson**2)/mat_b.contact_modulus_perp_pa)
                kh = 4*math.sqrt(pair_r)/(3*inverse)
                strike_radii = np.full(len(events), geom_a.dims_m[0], dtype=float)
                for i in np.flatnonzero(held):
                    ev = events[i]
                    w_ev = ev.energy_j if ev.energy_j is not None else .5*reduced_mass*ev.v_impact_m_s**2
                    depth_ev = (2.5*max(w_ev, 0.)/kh)**.4
                    strike_radii[i] *= math.sqrt(depth_ev/(depth_ev+roughness))
        bank = compile_body_resonator(mat, geom, support_table, points, contact_load=load,
                                      resolved_contact=resolved, strike_radii=strike_radii,
                                      structural_damping_scale=damping_scale)
        if resolved and geom.shape == "closed_hollow_box":
            # Both coupled lid-cavity modes and higher symmetric/frame modes radiate via volume velocity.
            ports = ("plate_11", "cavity", "frame")
            if not _plate_is_clamped(geom):
                ports += ("plate_31", "plate_13")
            radiating = np.isin(bank.labels, ports)
            bank = replace(bank, gain_rad=np.where(radiating, 0., bank.gain_rad))
        if not banks and support_table and geom.shape == "solid_block" and geom.support_boundary == "free":
            seated = np.array([ev.a_on_support for ev in events], dtype=bool)
            if np.any(seated):
                resting = compile_body_resonator(mat, replace(geom, support_boundary="table_resting"),
                                                 support_table, points, contact_load=load,
                                                 resolved_contact=resolved,
                                                 structural_damping_scale=damping_scale)
                if np.all(seated):
                    bank = resting
                else:
                    # Keep ringing states for both boundaries across lift-off.
                    # Each row excites only the bank supported at that instant.
                    bank = ModalBank(
                        np.r_[bank.frequency_hz, resting.frequency_hz], np.r_[bank.rt60_s, resting.rt60_s],
                        np.r_[bank.mass_kg, resting.mass_kg], np.r_[bank.gain_rad, resting.gain_rad],
                        np.column_stack((bank.per_event_pickup_gains*(~seated[:, None]),
                                         resting.per_event_pickup_gains*seated[:, None])),
                        bank.labels+resting.labels, np.r_[bank.loss_eta, resting.loss_eta])
        banks.append(bank)
    # A shared physical table has one order-invariant, causal driven set of modes per event.
    a_table = np.asarray(banks[0].labels) == "table"
    b_table = np.asarray(banks[1].labels) == "table"
    if a_table.any() and b_table.any() and np.sum(a_table) == np.sum(b_table):
        p_a = banks[0].per_event_pickup_gains.copy()
        p_b = banks[1].per_event_pickup_gains.copy()
        g_a = banks[0].gain_rad[a_table]
        g_b = banks[1].gain_rad[b_table]
        m_a = banks[0].mass_kg[a_table]
        m_b = banks[1].mass_kg[b_table]
        for i in range(len(events)):
            pa_i = p_a[i, a_table]
            pb_i = p_b[i, b_table]
            # Only combine when BOTH bodies are actually seated on the shared table on event i;
            # single-body table drives remain untouched on their own bank (strictly causal across lift-off!).
            if np.any(pa_i != 0.0) and np.any(pb_i != 0.0):
                ra = pa_i * g_a / m_a
                rb = pb_i * g_b / m_b
                rtot = np.hypot(ra, rb)
                p_a[i, a_table] = np.where(g_a > 0.0, 0.5 * rtot * m_a / np.maximum(g_a, 1.0e-30), 0.0)
                p_b[i, b_table] = np.where(g_b > 0.0, 0.5 * rtot * m_b / np.maximum(g_b, 1.0e-30), 0.0)
        banks[0] = replace(banks[0], per_event_pickup_gains=p_a)
        banks[1] = replace(banks[1], per_event_pickup_gains=p_b)

    # Pre-resolve per-event effective mass, impact speed, energy, and impulse for passivity bounds.
    ev_kin = []
    for ev in events:
        m_e = reduced_mass
        v_e = ev.v_impact_m_s
        if ev.energy_j is not None and m_e:
            work_speed = math.sqrt(2.0 * ev.energy_j / m_e)
            if v_e < work_speed:
                v_e = work_speed
            else:
                m_e = 2.0 * ev.energy_j / (v_e ** 2) if v_e > 0.0 else m_e
        e_in = ev.energy_j if ev.energy_j is not None else (0.5 * m_e * v_e * v_e if m_e else 0.0)
        imp_e = math.sqrt(2.0 * m_e * e_in) if (m_e and e_in > 0.0) else 0.0
        ev_kin.append((m_e, v_e, e_in, imp_e))

    # Shared two-bank per-event mobility budget + impulse-weighted simultaneous-event cluster energy bound.
    # Preserve reciprocal mobility for the contact solve before bounding
    # the two banks' acoustic excitation by the recorded impact work.
    def bound_pickups():
        p0 = banks[0].per_event_pickup_gains.copy()
        p1 = banks[1].per_event_pickup_gains.copy()
        m0 = banks[0].mass_kg
        m1 = banks[1].mass_kg
        for i in range(len(events)):
            m_e = ev_kin[i][0] or reduced_mass
            y_budget = 1.0 / (4.0 * m_e)
            y_a = float(np.sum(p0[i] ** 2 / m0)) if len(m0) else 0.0
            y_b = float(np.sum(p1[i] ** 2 / m1)) if len(m1) else 0.0
            y_tot = y_a + y_b
            if y_tot > y_budget * (1.0 + 1.0e-12):
                sc = math.sqrt(y_budget / y_tot)
                p0[i] *= sc
                p1[i] *= sc
        # Impulse-weighted coherent cluster energy bound within the same audio sample:
        # even under full elastic rebound (impulse <= 2*I_j), total modal kinetic energy
        # 2 * sum_k (sum_{j in grp} I_j * phi_{j,k})^2 / M_k never exceeds sum_{j in grp} E_j!
        visited = set()
        for i in range(len(events)):
            if i in visited:
                continue
            s_i = int(math.floor(events[i].time_s * 48000.0))
            grp = [
                j for j in range(len(events))
                if int(math.floor(events[j].time_s * 48000.0)) == s_i and abs(events[j].time_s - events[i].time_s) <= 1.0e-6
            ]
            visited.update(grp)
            if len(grp) > 1:
                imps = np.array([ev_kin[j][3] for j in grp], dtype=float)
                e_in_tot = sum(ev_kin[j][2] for j in grp)
                if e_in_tot > 0.0:
                    g0_w = (imps[:, None] * p0[grp]).sum(axis=0) if len(m0) else np.zeros(0)
                    g1_w = (imps[:, None] * p1[grp]).sum(axis=0) if len(m1) else np.zeros(0)
                    e_mod_max = 2.0 * (
                        (float(np.sum(g0_w ** 2 / m0)) if len(m0) else 0.0)
                        + (float(np.sum(g1_w ** 2 / m1)) if len(m1) else 0.0)
                    )
                    if e_mod_max > e_in_tot * (1.0 + 1.0e-12):
                        sc_c = math.sqrt(e_in_tot / e_mod_max)
                        for j in grp:
                            p0[j] *= sc_c
                            p1[j] *= sc_c
        banks[0] = replace(banks[0], per_event_pickup_gains=p0)
        banks[1] = replace(banks[1], per_event_pickup_gains=p1)

    if events and not rail_punch:
        bound_pickups()
    # A frame-constrained surface moves through its elastic coordinates.
    # Only rigid translation contributes to the accelerating-volume dipole.
    u_a, u_b = (0. if g.support_boundary in {"edge_clamped", "fixed_static"}
                else _displaced_volume_per_kg(g, mat) for g, mat in ((geom_a, mat_a), (geom_b, mat_b)))
    radius = _contact_radius(geom_a, geom_b) if pair_contact_radius_m is None else pair_contact_radius_m
    hardness = min(mat_a.indentation_hardness_pa, mat_b.indentation_hardness_pa)
    for i, ev in enumerate(events):
        m = reduced_mass
        v = ev.v_impact_m_s
        if ev.energy_j is not None:
            # Normal work includes the work of a drive between sampled frames.
            # Keep the reduced mass for an undersampled approach. At higher
            # measured speeds only a fraction of that mass participates.
            work_speed = math.sqrt(2*ev.energy_j/m)
            if v < work_speed:
                v = work_speed
            else:
                m = 2*ev.energy_j/v**2
        point_a = points_a[i]
        kd = contact_kd if ev.contact_kd is None else ev.contact_kd
        dynamic = (mat_a, mat_b)
        law = compute_two_body_contact_law(*dynamic, geom_a, geom_b, v, m, kd, pair_contact_radius_m=radius)
        if resolved and "porous_mat" not in (geom_a.shape,geom_b.shape):
            # A constant-loss viscoelastic solid has E'(f) proportional to
            # f^alpha, tan(pi*alpha/2)=eta. Treat the elastomer indentation
            # prior as a low-rate (1 Hz) modulus; keep radiating-body moduli.
            if any(mat.category=="elastomer" for mat in dynamic):
                for _ in range(3):
                    hz = max(1., .5/law.tau_c_s)
                    dynamic = tuple(replace(mat,contact_modulus_pa=mat.contact_modulus_pa*
                        hz**(2*math.atan(mat.loss_factor_eta)/PI)) if mat.category=="elastomer" else mat
                        for mat in (mat_a,mat_b))
                    law = compute_two_body_contact_law(*dynamic,geom_a,geom_b,v,m,kd,pair_contact_radius_m=radius)
        if resolved and geom_a.shape == "solid_cylinder" and geom_b.shape == "flat_plate":
            # An axial flat-ended punch progressively seats on the face.
            # Roughness restricts the engaged fraction of the punch radius.
            # Match its linear indentation work with the native Hertz law
            # at maximum compression, preserving measured event work.
            def punch_law(mass, speed):
                hertz = compute_two_body_contact_law(*dynamic,geom_a,geom_b,speed,mass,kd,
                                                     pair_contact_radius_m=radius)
                indentation = (1.25*mass*speed**2/hertz.k_hertz)**.4
                face = geom_a.dims_m[0]*indentation/(indentation+roughness)
                punch_k = 2*hertz.e_star_pa*face
                punch_travel = speed*math.sqrt(mass/punch_k)
                equivalent = max(hertz.k_hertz,1.25*mass*speed**2/punch_travel**2.5)
                return hertz._replace(k_hertz=equivalent,tau_c_s=hertz.tau_c_s*(hertz.k_hertz/equivalent)**.4)

            law = punch_law(m,v)
            if geom_b.support_boundary == "rail_supported" and not geom_b.is_static:
                # The slab does not recoil as a rigid lump. Match the final
                # kinetic energy of its driven modes to J^2/(2*M_drive).
                # A finite half-sine pulse weights each mobility by |F(f)/J|^2.
                bank = banks[1]
                mobility = bank.per_event_pickup_gains[i]**2/bank.mass_kg
                # The incoming approach speed is fixed before collision.
                # Only the relative degree of freedom accepts rebound work.
                incident_mass = m
                for _ in range(8):
                    ft = bank.frequency_hz*law.tau_c_s
                    spectrum = PI/4*(np.sinc(ft+.5)+np.sinc(ft-.5))
                    inv = (0. if geom_a.is_static else 1/ma) + mobility @ spectrum**2
                    if inv <= 0.:
                        break
                    m = min(incident_mass,1/inv)
                    if ev.measured_load and ev.energy_j is not None and ev.measured_load[0] > 0:
                        # An actuator can continue to do normal work during
                        # loading. The elastic pulse is bounded by both the
                        # recorded work and the integrated normal reaction.
                        impulse = ev.measured_load[0]
                        v = min(math.sqrt(2*ev.energy_j/m),impulse/(2*m))
                    law = punch_law(m,v)
        compliance = 0.
        if not (geom_a.shape in SHELLS and geom_b.shape in SHELLS):
            compliance = (_surface_compliance(mat_a, geom_a, point_a, law.tau_c_s, resolved)
                          + _surface_compliance(mat_b, geom_b, ev.point_b, law.tau_c_s, resolved))
        if geom_a.shape in SHELLS and geom_b.shape in SHELLS:
            # Beyond one wall gauge of local indentation the shell flexes in series.
            force = law.k_hertz**.4*(1.25*m*v*v)**.6
            for shell, stock in ((geom_a, mat_a), (geom_b, mat_b)):
                r, _, gauge = shell.dims_m
                bending_k = 8*stock.youngs_pa*gauge**2/(r*math.sqrt(12*(1-stock.poisson**2)))
                # Average the yielded annular area over the growing indentation.
                yield_fraction = max(0., 1-(bending_k*gauge/force)**2)
                compliance += yield_fraction/bending_k
        if compliance:
            law = compute_two_body_contact_law(*dynamic, geom_a, geom_b, v, m, kd, compliance, pair_contact_radius_m=radius)
        # Hertz trial pressure compared with mean indentation hardness at
        # gross plastic flow. Above onset the rebounding elastic contact
        # carries a smaller fraction of the work into coherent vibration.
        indentation = (1.25*m*v*v/law.k_hertz)**.4
        peak_force = law.k_hertz*indentation**1.5
        patch = (3*peak_force*radius/(4*law.e_star_pa))**(1/3)
        mean_pressure = peak_force/(PI*patch**2)
        if mean_pressure > hardness:
            # A fully plastic impression supports F = H*pi*R*delta.
            # Its additional local travel is in series with any panel flex.
            extra_travel = patch**2/radius*(mean_pressure/hardness-1.)
            law = compute_two_body_contact_law(*dynamic, geom_a, geom_b, v, m, kd,
                                               compliance + extra_travel/peak_force, pair_contact_radius_m=radius)
            recoil = (hardness/mean_pressure)**.625
            restitution = _restitution_from_hc_b(law.diss_hc * v)
            law = law._replace(diss_hc=_hc_b_from_restitution(restitution * recoil) / v)
            for bank in banks:
                bank.per_event_pickup_gains[i] *= recoil
            # Derive post-plastic force and plastic contact footprint from final constitutive state.
            indentation = (1.25*m*v*v/law.k_hertz)**.4
            peak_force = law.k_hertz*indentation**1.5
            patch = math.sqrt(peak_force/(PI*hardness))
        cutoff = min(.8/law.tau_c_s, 8500.)
        # Signed compact accelerating-body dipole at 1 m with equal-and-opposite
        # forces (+F on A, -F on B) and center-to-center propagation phase delay.
        # A shell reduces only its own displaced-volume contribution.
        if rail_punch:
            direct = RHO_AIR/(2*C_AIR)*3*u_a/(4*PI*math.sqrt(3))
        else:
            sep_m = (abs(dipole_radii[1] - dipole_radii[0])
                     if geom_a.support_boundary == "nested_in_vessel"
                     else (dipole_radii[0] + dipole_radii[1]))
            alpha_dip = PI * sep_m / max(C_AIR * law.tau_c_s, 1.0e-12)
            mean_sq_dip = max(0.0, (u_a*u_a + u_b*u_b)/3.0 - 2.0*u_a*u_b*_dipole_cross_integral(alpha_dip))
            direct = (RHO_AIR/(2*C_AIR) * 3/(4*PI)) * (1-pore)**2 * math.sqrt(mean_sq_dip)
        rolling_pair = geom_a.support_boundary == geom_b.support_boundary == "table_resting"
        if geom_a.shape == geom_b.shape == "solid_sphere" and (support_table or rolling_pair):
            aperture = support_table.radius_m if support_table else math.sqrt(2*C_AIR*geom_a.radius_m/cutoff)
            ka = 2*PI*cutoff*aperture/C_AIR
            direct *= 1+ka**2/(1+ka**2)
        rough_fraction = min(1., roughness/radius)
        texture = (direct/law.tau_c_s * math.sqrt(rough_fraction)*(1-pore)
                   / (1+(transit/law.tau_c_s)**2))
        skin = 0.
        # Dynamic surface compliances matching law.e_star_pa identically so C_i/(C_a+C_b) in [0, 1].
        c_pair = [
            (1.0 - dm.poisson**2) / (dm.contact_modulus_perp_pa if gg.face_indentation else dm.contact_modulus_pa)
            for dm, gg in zip(dynamic, (geom_a, geom_b))
        ]
        c_total = c_pair[0] + c_pair[1]
        radiators = []
        fronts = []
        for idx_b, (mat, g, other, local_mass, bank) in enumerate((
            (mat_a, geom_a, geom_b, ma, banks[0]), (mat_b, geom_b, geom_a, mb, banks[1])
        )):
            # In a thin bonded layer the backing carries part of the force.
            # Footprint follows indentation geometry, not half-space force alone.
            acoustic_patch = min(patch, math.sqrt(radius*indentation)) if g.is_static and g.shape == "porous_mat" else patch
            other_mat = mat_b if mat is mat_a else mat_a
            radiators.extend(_volume_radiators(mat, g, other, local_mass, bank, i, acoustic_patch, other_mat=other_mat))
            if resolved and g.shape in {"flat_plate","closed_hollow_box","thin_bowl_shell"} and other.shape not in SHELLS:
                # Early outgoing bending wave. The first J0 lobe sweeps
                # 2*pi*j01*J1(j01)/k_b^2 of surface, k_b^2 = omega/beta.
                # Rayleigh pressure rho_air*dU/dt/(2*pi*r), divided by the
                # point impedance 8*rho*h*beta, gives Pa/N at one metre.
                h = g.wall_thickness_m or g.dims_m[2]
                beta = _plate_scale(mat,h)
                span = 2*g.radius_m if g.shape in SHELLS else min(g.dims_m[:2])
                if h < span/4:
                    areal_mass = mat.density_kg_m3*h
                    if g.support_boundary == "rail_supported":
                        areal_mass = g.mass_kg/g.area_m2
                        axes,shear = _wood_axes(mat)
                        et = axes[2]
                        ex = g.flexural_modulus_pa or mat.youngs_pa
                        d11 = ex*h**3/(12*(1-mat.poisson**2*et))
                        theta = (np.arange(32)+.5)*PI/64
                        cx,sy = np.cos(theta)**2,np.sin(theta)**2
                        cross = mat.poisson*et+2*shear[2]*(1-mat.poisson**2*et)
                        rigidity = d11*(cx**2+2*cross*cx*sy+et*sy**2)
                        beta = 1/np.mean(np.sqrt(areal_mass/rigidity))
                    impedance = 8*areal_mass*beta
                    transmission = impedance/(impedance + peak_force/v)
                    pressure = 1.24846*RHO_AIR*transmission/(8*areal_mass)
                    if g.shape in SHELLS:
                        r, depth, _ = g.dims_m
                        pressure *= math.sin(2*math.atan(depth/r))
                    elif g.shape == "flat_plate" and g.is_static:
                        pressure *= min(1., 2*PI*h/(C_AIR*law.tau_c_s))
                    elif g.shape == "flat_plate":
                        pressure /= math.sqrt(3)  # angle-averaged free-panel dipole
                    low = beta*(PI/span)**2/(2*PI)
                    footprint = max(patch,h)
                    high = min(beta/(2*PI*footprint**2), C_AIR/(2*footprint))
                    if g.support_boundary == "rail_supported":
                        cs = math.sqrt(5/6*ex*math.sqrt(shear[0]*shear[1])*h/areal_mass)
                        high = min(beta/(2*PI*patch**2*math.hypot(1.,beta/(cs*patch))),
                                   C_AIR/(2*patch))
                    if g.shape == "flat_plate":
                        aperture = span
                        if g.support_boundary == "rail_supported":
                            aperture = min(span,2*math.sqrt(beta*law.tau_c_s))
                        high = min(high,C_AIR/aperture)
                    if high > low:
                        fronts.append((pressure,low,high))
            if g.shape == "solid_sphere" and mat.category == "elastomer":
                skin_patch = min(g.radius_m, patch)
                compliance_share = c_pair[idx_b] / c_total if c_total > 0.0 else 0.5
                skin += RHO_AIR*g.radius_m*skin_patch*compliance_share/(2*g.mass_kg)
        puff = math.hypot(*(port.puff_pa_per_n for port in radiators))
        engaged_radius = 0.
        if rail_punch:
            work = .5*m*v*v
            ev_kin[i] = (m, v, work, m*v)
            hertz_k = 4/3*law.e_star_pa*math.sqrt(radius)
            ind_eng = (1.25*m*v*v/hertz_k)**.4
            engaged_radius = geom_a.dims_m[0]*ind_eng/(ind_eng+roughness)
        contacts.append(CompiledContact(ev.time_s, v, m, law, cutoff, direct, texture, puff,
                                        tuple(radiators), skin, tuple(fronts), ev.measured_load, ev.load_intervals, engaged_radius,
                                        banks[1].per_event_pickup_gains[i] if rail_punch else None))
    if events and rail_punch:
        bound_pickups()
    box_work = tuple(kin[2] for kin in ev_kin) if "closed_hollow_box" in (geom_a.shape, geom_b.shape) else ()
    return CompiledImpactPlan(*banks, tuple(contacts), transit, resolved,
                              geom_a.mass_kg if rail_punch else 0., box_work)


@dataclass(frozen=True)
class CompiledSlidePlan:
    mu: float
    strip: str
    roughness_m: float
    grain_depth: float
    cutoff_hz: float
    pressure_per_sqrt_w: float
    receiver: ModalBank
    structural_share: float
    baffle_radius_m: float
    rolling_work_fraction: float = 1.
    bump_slope: float = 0.
    pressure_corner_hz: float = 0.
    normal_pressure_per_sqrt_w: float = 0.
    plate_work_share: float = 1.
    click_corner_hz: float = 0.
    click_share: float = 0.
    correlation_m: float = 0.
    roll_radius_m: float = 0.
    roll_slope: float = 0.
    edge_pressure_per_sqrt_w: float = 0.
    slider: ModalBank | None = None
    slider_share: float = 0.
    hertz_m_per_cuberoot_n: float = 0.
    footprint_width_m: float = 0.
    reference_load_n: float = 0.
    release_corner_hz: float = 0.
    summit_hertz_m_per_cuberoot_n: float = 0.
    surface_profiles: tuple = ()
    pressure_credit_per_w: float | None = None


def _slide_plate_efficiency(mat, geom, cutoff):
    # Band-averaged plate point impedance, 8 sqrt(D rho h), in N s/m.
    h = geom.wall_thickness_m or geom.dims_m[2]
    z_plate = 8*mat.density_kg_m3*h*_plate_scale(mat, h)
    total = weight_sum = 0.
    for m, n, hz in _table_modes(mat, geom):
        # In one lobe the mean squared normal velocity of sin(mx) sin(ny)
        # is 1/4 of its antinode value. Opposed lobes lose far-field coherence.
        area = geom.area_m2/(4*m*n)
        ka_sq = (2*PI*hz/C_AIR)**2 * area/PI
        z_air = AIR_IMPEDANCE*area*ka_sq/(1+ka_sq)
        weight = 1/(1+(hz/cutoff)**8)  # fourth-order patch filter, squared magnitude
        total += weight*4*z_air*z_plate/(z_air+z_plate)**2
        weight_sum += weight
    return total/weight_sum if weight_sum else 0.


def panel_radiation(material, dimensions, mass, frequency):
    """Fraction of stored flexural energy lost into air on a vibrating face."""
    length, width, gauge = sorted((float(d) for d in dimensions), reverse=True)
    if length <= 0.0 or width <= 0.0 or gauge <= 0.0 or mass <= 0.0 or frequency <= 0.0:
        return 0.0
    area = length * width / 4.0  # mean-square mode shape on a rectangular face
    ka2 = (2.0 * PI * frequency / C_AIR) ** 2 * area / PI
    radiation = AIR_IMPEDANCE * area * ka2 / (1.0 + ka2)
    modal_mass = min(float(mass), material.density_kg_m3 * length * width * gauge) / 4.0
    eta_eff = material.loss_factor_eta * (max(float(frequency), 1.0) / 250.0) ** material.eta_freq_exp
    internal = 2.0 * PI * frequency * modal_mass * eta_eff
    denom = radiation + internal
    return radiation / denom if denom > 0.0 else 0.0


def _panel_radiation_efficiency(mat, dims, mass, cutoff):
    """Resonant stored-energy flexural panel radiation efficiency for edge/curved-track excitation."""
    return panel_radiation(mat, dims, mass, cutoff)


def compile_two_body_slide_plan(mat_a, mat_b, geom_a, geom_b, contact_mu, *,
                                support_table=None, rolling=False, guided=False,
                                fixture_mass_kg: float = 0.,
                                contact_kd: float | None = None,
                                preload_n: float | None = None,
                                smooth_patch: bool = False,
                                edge_contact: bool = False,
                                rolling_friction_m: float | None = None,
                                roll_radius_m: float | None = None,
                                slider_material: SIMaterialPrior | None = None):
    if contact_kd is not None and (not math.isfinite(contact_kd) or contact_kd < 0.0):
        raise ValueError("Invalid slide contact dashpot")
    if preload_n is not None and (not math.isfinite(preload_n) or preload_n < 0.0):
        raise ValueError("Invalid slide preload")
    rough = math.hypot(mat_a.surface_roughness_m, mat_b.surface_roughness_m)
    mu = math.sqrt(mat_a.mu_dynamic*mat_b.mu_dynamic) if contact_mu is None else max(0., float(contact_mu))
    e_star = reduced_modulus(mat_a, mat_b)
    impedance = math.sqrt(e_star*math.sqrt(mat_a.density_kg_m3*mat_b.density_kg_m3))
    local = 4*AIR_IMPEDANCE*impedance/(AIR_IMPEDANCE+impedance)**2
    pore = max(mat_a.porosity_fibrous, mat_b.porosity_fibrous)
    length = max(geom_b.dims_m[:2])
    load_eff = preload_n if (preload_n is not None and preload_n > 0.0) else geom_a.mass_kg * 9.81
    # The load-bearing summit is bounded by the nominal contact face. Spatial
    # averaging broadens the roughness correlation over its Hertz diameter.
    radius = _contact_radius(geom_a, geom_b)
    patch = min((3*load_eff*radius/(4*e_star))**(1/3),
                geom_a.radius_m, geom_b.radius_m)
    # Use the geometric mean of the ball and support travel scales for roll.
    speed_scale = math.sqrt(9.81*(math.sqrt(geom_a.radius_m*length) if rolling else length))
    spatial_scale = 2*patch
    is_flat_receiver = geom_b.shape in {"flat_table", "flat_plate"}
    # Keep Hertz diameter spatial scale 2*patch invariant to whether contact_radius_m repeats sphere radius.
    cutoff = min(8500., speed_scale/(2*PI*math.hypot(rough, spatial_scale)))
    rolling_fraction = 1/3 if rolling else 1.
    bump_slope = rough/math.hypot(patch, rough)
    strip = mat_b.scrape_strip or mat_a.scrape_strip
    corner_ratio = 0.5 if rolling else 0.0
    if guided:
        # A guided tool also drives the receiver normal to the mean surface.
        # The contact renews across a summit rather than a full block footprint.
        if pore > .5:
            texture_mat = mat_a if mat_a.porosity_fibrous >= mat_b.porosity_fibrous else mat_b
            strip = texture_mat.scrape_strip
            frame_compliance = 3*(1-2*texture_mat.poisson)/texture_mat.youngs_pa
            pore_bulk = 1/(pore/(RHO_AIR*C_AIR**2)+(1-pore)*frame_compliance)
            pore_speed = math.sqrt(pore_bulk/texture_mat.density_kg_m3)
            width = 2*math.sqrt(texture_mat.surface_roughness_m*patch)
            cutoff = min(8500., pore_speed/(2*PI*width))
            corner_ratio = 0.5
        elif geom_a.contact_radius_m is not None:
            if mat_a.category == "stone":
                strip = mat_a.scrape_strip
            cutoff = min(8500., speed_scale/(2*PI*math.hypot(patch, rough/2)))
            if mat_a.category == "metal":
                width = max(geom_a.dims_m) if geom_a.shape == "flat_table" else sorted(geom_a.dims_m)[1]
                cutoff = min(cutoff, C_AIR/(2*width))
            corner_ratio = 0.5
        else:
            cutoff = min(8500., speed_scale/(2*PI*math.hypot(rough, patch/2)))
            corner_ratio = bump_slope / 2.0
    # Close contact dashpot cutoff BEFORE computing pressure_corner_hz, plate efficiency,
    # structural_share, and pressure gains so all dependent fields agree in ONE pass.
    if smooth_patch and contact_kd and contact_kd > 0.0:
        r_kd = geom_a.contact_radius_m or min(geom_a.dims_m) / 2.0
        k_t = (6.0 * (e_star ** 2) * r_kd * load_eff) ** (1.0 / 3.0)
        f_d = k_t / (2.0 * PI * contact_kd)
        if f_d > 0.0:
            cutoff = 1.0 / math.hypot(1.0 / cutoff, 1.0 / f_d)
    pressure_corner = cutoff * corner_ratio

    load = (geom_a, mat_a) if geom_b.is_static and mat_b.category == "elastomer" else None
    bank = compile_body_resonator(mat_b, geom_b, support_table, contact_load=load)
    flexural = 0.
    if is_flat_receiver and ("plate" in bank.labels or (rolling and "pad_shear" in bank.labels)):
        flexural = (1-local)*_slide_plate_efficiency(mat_b, geom_b, cutoff)
    if rolling and geom_b.shape == "thin_bowl_shell" and len(bank.frequency_hz):
        # Normal point mobility of the curved wall. Bending resistance is
        # in quadrature with membrane stiffness from the shell curvature.
        h = geom_b.wall_thickness_m or geom_b.dims_m[2]
        omega = 2*PI*bank.frequency_hz
        cap_radius = (geom_b.dims_m[0]**2 + geom_b.dims_m[1]**2)/(2*geom_b.dims_m[1])
        stiffness = mat_b.youngs_pa*h*(h/cap_radius)
        impedance = np.hypot(8*mat_b.density_kg_m3*h*_plate_scale(mat_b, h), stiffness/omega)
        area = geom_b.area_m2/4
        ka = omega*math.sqrt(area/PI)/C_AIR
        air = AIR_IMPEDANCE*area*ka**2/(1+ka**2)
        transmission = 4*air*impedance/(air+impedance)**2
        weights = bank.gain_rad**2/(1+(bank.frequency_hz/cutoff)**4)
        flexural = (1-local)*float(np.dot(weights, transmission))/max(float(weights.sum()), 1.e-30)
    slider = None
    slider_eff = 0.
    if smooth_patch:
        # Equal traction acts at both ports. Average modal mobility is
        # proportional to inverse point impedance. Air loading consumes a
        # fraction of the available work at each port.
        slider_shape = geom_a
        if geom_a.shape == "solid_block" and min(geom_a.dims_m) < max(geom_a.dims_m)/4:
            slider_shape = replace(geom_a, shape="flat_plate", dims_m=tuple(sorted(geom_a.dims_m, reverse=True)))
        bank = replace(bank, gain_rad=bank.gain_rad*abs(bank.per_event_pickup_gains[0]))
        stock = slider_material or mat_a
        slider_shape = replace(slider_shape, material=stock.name, material_prior=stock)
        slider = compile_body_resonator(stock, slider_shape)
        if not len(slider.frequency_hz):
            # Short stiff stock can have no audible free modes. Its inertia
            # still rocks on the tangent stiffness of the loaded summits.
            stiffness = 2*e_star*patch
            omega = math.sqrt(stiffness/geom_a.mass_kg)
            hz = omega/(2*PI)
            eta = stock.loss_factor_eta + (contact_kd or 0.)/(geom_a.mass_kg*omega)
            if 0 < hz < AUDIO_BAND_HZ and 0 < eta < 2:
                slider = ModalBank(np.array([hz]), np.array([math.log(1000)/(PI*hz*eta)]),
                    np.array([geom_a.mass_kg]), np.array([RHO_AIR*geom_a.area_m2*hz]),
                    np.ones((1, 1)), ("contact_compliance",), np.array([eta]))
        def conductance(mat, geom, modes):
            if not len(modes.frequency_hz):
                return 0.
            h = geom.wall_thickness_m or min(geom.dims_m)
            impedance = 8*mat.density_kg_m3*h*_plate_scale(mat, h)
            return AIR_IMPEDANCE*geom.area_m2/impedance
        ga = conductance(stock, slider_shape, slider)
        gb = conductance(mat_b, geom_b, bank)
        slider_eff = ga/(1+ga+gb)
        flexural = min(1-local, max(flexural, gb/(1+ga+gb)))
        slider_eff = min(slider_eff, 1-local-flexural)
    elif guided and geom_a.contact_radius_m and mat_a.category == "metal":
        blade = replace(geom_a, shape="flat_table")
        blade_bank = compile_body_resonator(mat_a, blade)
        blade_eff = (1-local-flexural)*_slide_plate_efficiency(mat_a, blade, cutoff)
        if len(blade_bank.frequency_hz) and blade_eff > 0.:
            def face_gains(face, efficiency):
                return math.sqrt(efficiency)*face.gain_rad/max(face.gain_rad.sum(), 1.e-15)
            bank = ModalBank(np.r_[bank.frequency_hz, blade_bank.frequency_hz],
                             np.r_[bank.rt60_s, blade_bank.rt60_s], np.r_[bank.mass_kg, blade_bank.mass_kg],
                             np.r_[face_gains(bank, flexural), face_gains(blade_bank, blade_eff)],
                             np.column_stack((bank.per_event_pickup_gains, blade_bank.per_event_pickup_gains)),
                             bank.labels+blade_bank.labels, np.r_[bank.loss_eta, blade_bank.loss_eta])
            flexural += blade_eff
    free_block = not guided and not rolling and geom_a.shape == "solid_block" and geom_b.shape == "flat_table"
    if free_block and bank.plate_wavenumbers is not None:
        # Top-face traction applies a bending moment F*h/2. Average the
        # unresolved heading in power, then integrate over the loaded face.
        plate = np.asarray(bank.labels) == "plate"
        kx, ky = bank.plate_wavenumbers[plate].T
        l, w = geom_a.dims_m[:2]
        h = geom_b.wall_thickness_m or geom_b.dims_m[2]
        slope = rough*math.sqrt(2/(l*w))
        footprint = np.abs(np.sinc(kx*l/(2*PI))*np.sinc(ky*w/(2*PI)))
        projection = np.minimum(1., footprint*np.hypot(slope, h*np.hypot(kx, ky)/math.sqrt(8)))
        weights = bank.gain_rad[plate]**2/(1+(bank.frequency_hz[plate]/cutoff)**8)
        flexural *= float(weights @ projection**2/weights.sum()) if weights.any() else 0.
        gains = bank.gain_rad.copy()
        gains[plate] *= projection
        bank = replace(bank, gain_rad=gains)
    transmission = local+flexural+slider_eff
    ratio = math.sqrt(mat_a.mu_dynamic*mat_b.mu_dynamic/(mat_a.mu_static*mat_b.mu_static))
    release = max(0., 1-ratio**2)
    elastic_share = release/(release+2*ratio) if release else 0.
    elastic_share *= math.exp(-PI*max(mat_a.loss_factor_eta, mat_b.loss_factor_eta))
    if rolling:
        elastic_share *= rolling_fraction
    elif guided:
        normal_share = bump_slope**2
        elastic_share += (1-elastic_share)*normal_share
    # A distributed traction loses coherence as the footprint moves away.
    rt_bank = bank.rt60_s
    if len(rt_bank):
        transit = min(geom_a.dims_m[:2])/math.sqrt(9.81*length)
        # Patch transit is an amplitude correlation time. Convert to the
        # bank's 60 dB decay convention before adding independent loss rates.
        if smooth_patch:
            transit *= math.log(1000.)
        rt_bank = 1.0 / (1.0 / rt_bank + 1.0 / transit)
    radiating_fraction = 1-pore
    if guided and pore > .5:
        loss = max(mat_a.loss_factor_eta, mat_b.loss_factor_eta)
        if len(rt_bank):
            rt_bank = 1.0 / (1.0 / rt_bank + PI * bank.frequency_hz * pore * loss / math.log(1000))
        radiating_fraction = math.hypot(1-pore, pore*math.exp(-PI*max(mat_a.loss_factor_eta, mat_b.loss_factor_eta)))
    # Contact dashpot modal loading closed in Layer 2.
    if contact_kd and contact_kd > 0.0 and len(rt_bank):
        damping = contact_kd
        if smooth_patch:
            # The solver damper measures relative normal motion at the port.
            # Refer it to modal coordinates through the local mode shapes.
            damping = damping*bank.per_event_pickup_gains[0]**2
        rate_kd = math.log(1000.0) / rt_bank + damping / (2.0 * bank.mass_kg)
        rt_bank = math.log(1000.0) / rate_kd
    # Keep bank loss_eta strictly consistent with final rt60_s.
    eta_bank = np.log(1000.0) / (PI * bank.frequency_hz * rt_bank) if len(bank.frequency_hz) else bank.loss_eta
    bank = replace(bank, rt60_s=rt_bank, loss_eta=eta_bank)

    blade_edge = (mat_a.category == "metal" and geom_a.contact_radius_m is not None
                  and geom_a.contact_radius_m <= .005 and geom_a.shape != "flat_table")
    if guided and (blade_edge or mat_a.category == "porous_soft" and pore > .5):
        radiating_fraction *= math.sqrt(2*PI)

    tangential_work = transmission*elastic_share
    if not rolling and geom_a.shape == geom_b.shape == "solid_block":
        # On thick stock there is little panel mobility. Summit height
        # variations lift the slider against its weight. Use the Hertz
        # tangent stiffness and the exposed top's baffled piston resistance.
        omega = math.sqrt(2*e_star*patch/geom_a.mass_kg)
        area = geom_a.area_m2
        ka = omega*geom_a.radius_m/C_AIR
        resistance = AIR_IMPEDANCE*area*ka**2/(1+ka**2)
        loss = geom_a.mass_kg*omega*(mat_a.loss_factor_eta+mat_b.loss_factor_eta)
        normal_work = bump_slope**2 * resistance/(resistance+loss+(contact_kd or 0.))
        tangential_work += (1-elastic_share)*normal_work
    p_tang = math.sqrt(AIR_IMPEDANCE*tangential_work/(4*PI))*radiating_fraction
    # Rolling losses and summit compression both consume normal work. The
    # fluctuating elastic moment cannot exceed N*a times the local slope
    # (a is the Hertz radius). An authored resistance arm b can also
    # represent bulk losses outside this coherent contact patch.
    r_roll = float(roll_radius_m or geom_a.contact_radius_m or geom_a.radius_m)
    summit_slope = min(bump_slope, rough/(4*r_roll))
    r_slope = math.hypot(summit_slope, max(0., rolling_friction_m or 0.)/r_roll)
    recoverable = math.exp(-PI*max(mat_a.loss_factor_eta, mat_b.loss_factor_eta))
    elastic_arm = patch*bump_slope
    loss_arm = max(0., rolling_friction_m or 0.)
    # Only the fluctuating elastic force radiates. Its mean-square share
    # in the quadrature rolling moment precedes the impedance transmission.
    coherent = elastic_arm/max(math.hypot(elastic_arm, loss_arm), 1e-15)
    normal_transfer = coherent**2 * recoverable * rough/math.hypot(rough, patch**2/r_roll)
    p_norm = radiating_fraction*math.sqrt(AIR_IMPEDANCE*flexural*normal_transfer/(2*PI)) if rolling else 0.0
    struct_share = (flexural+slider_eff) / transmission if transmission > 0.0 else 0.0
    edge_p = 0.0
    if edge_contact and len(bank.frequency_hz) > 0:
        h_rec = geom_b.wall_thickness_m or min(geom_b.dims_m)
        eff_edge = _panel_radiation_efficiency(mat_b, (geom_b.dims_m[0], geom_b.dims_m[1], h_rec), geom_b.mass_kg, cutoff)
        angle = bump_slope if rolling else min(1.0, max(geom_a.dims_m) / max(geom_b.dims_m[:2])) / math.sqrt(6.0)
        edge_p = math.sqrt(AIR_IMPEDANCE * eff_edge / (2.0 * PI)) * angle
        p_tang_new = math.hypot(p_tang, edge_p)
        if p_tang_new > 0.0:
            struct_share = (struct_share * p_tang**2 + edge_p**2) / (p_tang_new**2)
        p_tang = p_tang_new
        p_norm = math.hypot(p_norm, edge_p*math.sqrt(normal_transfer)) if rolling else 0.0

    if (rolling and is_flat_receiver and geom_b.support_boundary == "table_resting"
            and not geom_b.is_static and "plate" in bank.labels):
        # Normal rolling work already enters the panel mechanically. The ball
        # and panel mobilities divide that work before internal and air losses
        # compete. The thin wall's bending impedance scales as gauge squared.
        h = geom_b.wall_thickness_m or geom_b.dims_m[2]
        z_panel = 8*mat_b.density_kg_m3*h*_plate_scale(mat_b, h)
        omega = 2*PI*cutoff
        inertance = geom_a.mass_kg*omega
        coupled = inertance**2/(math.hypot(inertance, z_panel, omega*fixture_mass_kg)**2)
        efficiency = panel_radiation(mat_b, geom_b.dims_m, geom_b.mass_kg, cutoff)
        extra = (1-flexural)*coupled*efficiency/2  # two panel faces
        p_norm = math.hypot(p_norm, radiating_fraction*math.sqrt(AIR_IMPEDANCE*extra*normal_transfer/(2*PI)))
    elif rolling and geom_b.shape == "thin_bowl_shell" and len(bank.frequency_hz):
        # Energy placed in the fundamental wall motion radiates through the
        # bowl aperture. Use the participating wall mass, not the mass of a
        # block filling the bowl. The contact patch limits the incident band.
        i = np.argmin(bank.frequency_hz)
        m_wall = bank.mass_kg[i]
        matched = 4*geom_a.mass_kg*m_wall/(geom_a.mass_kg+m_wall)**2
        bandwidth = cutoff**2/(cutoff**2+bank.frequency_hz[i]**2)
        air_loss = air[i]/(air[i]+omega[i]*m_wall*mat_b.loss_factor_eta)
        # A moving normal reaction also bends the curved wall as its line of
        # action rotates. This work need not overcome the ball's hysteretic
        # rolling moment a second time to radiate through the aperture.
        # On a spherical cap, area is uniform in cos(theta). The mean
        # squared transverse component of the unit normal is <sin²(theta)>.
        sag = geom_b.dims_m[1]/cap_radius
        turning = sag*(1-sag/3)
        normal_eff = flexural*normal_transfer + (1-flexural)*matched*bandwidth*air_loss*recoverable*turning
        p_norm = radiating_fraction*math.sqrt(AIR_IMPEDANCE*normal_eff/(2*PI))

    cutting = smooth_patch and (mat_a.category == "stone" or
                                (mat_a.category == "metal" and geom_a.shape == "flat_plate"
                                 and geom_a.contact_radius_m))
    if cutting:
        # Roughness redirects traction through the local slope. Independent
        # cutting junctions scatter this share into broadband board motion.
        struct_share *= mu**2 / max(mu**2 + bump_slope**2, 1.e-30)
        # A loaded junction sees the opposite body's point impedance through
        # the Hertz spring. Its real part damps both driven modal banks.
        def loaded_modes(modes, other, geometry, port_dashpot=0.):
            h = geometry.wall_thickness_m or min(geometry.dims_m)
            resistance = 8*other.density_kg_m3*h*_plate_scale(other, h)
            omega = 2*PI*modes.frequency_hz
            damping = resistance / (1+(omega*resistance/(2*e_star*patch))**2)
            if port_dashpot and len(omega):
                damping += port_dashpot*modes.per_event_pickup_gains[0]**2
            eta = modes.loss_eta + damping/(modes.mass_kg*omega)
            return replace(modes, loss_eta=eta, rt60_s=2*math.log(1000)/(omega*eta))
        bank = loaded_modes(bank, stock, slider_shape)
        # The normal dashpot also sees motion of the tool at this port. A
        # lumped contact-compliance mode already contains its solver damping.
        slider_kd = 0. if "contact_compliance" in slider.labels else contact_kd
        slider = loaded_modes(slider, mat_b, geom_b, slider_kd)

    # Closed receiver plate work fraction (always using receiver gauge h_b, NEVER moving tool width).
    h_receiver = geom_b.wall_thickness_m or geom_b.dims_m[2]
    dashpot = contact_kd or 0.
    if rolling:
        # The solver dashpot acts on normal approach. A rolling centre climbs
        # a summit of height h over a chord ~sqrt(2*R*h), so its squared
        # normal velocity is bounded by 2*h/R times the travel speed squared.
        dashpot *= min(bump_slope**2, 2*rough/r_roll)
    pw_share = plate_work_fraction(mat_b, h_receiver, dashpot) if dashpot > 0. else 1.0

    # Closed summit compression pulse corner frequency & correlation spacing.
    spacing = rough / max(bump_slope, np.finfo(float).eps)
    corr_m = (float(np.clip(math.sqrt(rough * spacing), 50.0e-6, 300.0e-6)) / math.hypot(1.0, mu)
              if (smooth_patch and pore < 0.5) else spacing * (1.0 - pore))
    m_asp = (4.0 * PI / 3.0) * mat_a.density_kg_m3 * (rough ** 3)
    tau_asp = hertz_duration(m_asp, rough, e_star, math.sqrt(2.0 * 9.81 * rough))
    tool_width = min(geom_a.dims_m[:2])
    click_corner = min(0.45 * 48_000.0, 1.0 / (2.0 * (tau_asp + tool_width / C_AIR)))
    release_corner = click_corner
    if smooth_patch:
        click_corner = min(click_corner, cutoff) * math.sqrt(pw_share) / math.hypot(1.0, mu)
    click_share = (bump_slope ** 2) * (1.0 - mat_a.porosity_fibrous) * (1.0 - mat_b.porosity_fibrous)

    surface_profiles = []
    if smooth_patch:
        # Treat interlocking slopes on the two faces as independent. The
        # friction angle bounds each slope, and pores reduce its solid area.
        for face in (mat_a, mat_b):
            slope = math.sqrt(max(face.mu_static**2-face.mu_dynamic**2, 0.))*(1-face.porosity_fibrous)
            if slope > 0:
                surface_profiles.append((face.scrape_strip, slope, face.surface_roughness_m/slope))
        strip = (mat_a if mat_a.surface_roughness_m > mat_b.surface_roughness_m else mat_b).scrape_strip
        if mat_a.category == "stone":
            strip = mat_a.scrape_strip
        # RMS summit spacing and parallel contact paths are separate lengths.
        corr_m = math.hypot(rough, math.sqrt(rough*spacing)*(1-pore))
        # Elastic unloading competes with bending. Asperities submerged by
        # the mean indentation no longer produce distinct compression pulses.
        indentation = patch**2/radius
        burst = click_share*rough/math.hypot(rough, indentation, patch)
        click_share = struct_share*burst/(1+burst)
    # Direct normal radiation from the upper table face occupies a hemisphere.
    return CompiledSlidePlan(
        mu, strip, rough, math.sqrt(mu)*(1-pore), cutoff,
        p_tang, bank, struct_share,
        geom_b.radius_m if (flexural > 0.0 or edge_p > 0.0) else 0.,
        rolling_fraction, bump_slope, pressure_corner, p_norm,
        pw_share, click_corner, click_share, corr_m, r_roll, r_slope, edge_p,
        slider, slider_eff/max(slider_eff+flexural, 1.e-30),
        (3*radius/(4*e_star))**(1/3), min(geom_a.dims_m[:2]), load_eff, release_corner,
        (3*corr_m**2/(4*e_star*rough))**(1/3), tuple(surface_profiles),
        p_tang**2 if free_block else None,
    )

