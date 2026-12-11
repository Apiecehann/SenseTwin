"""Independent orthotropic rail Ritz reference for Issue 3 acceptance.

This module deliberately imports no graph/group compiler. It implements the
Kirchhoff plate energy, transverse-shear correction and Hertz line springs from
physics.md, including all three fixture members and the bench legs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.linalg import eigh

from rail_boundary_reference import EdgeBoundary

WOOD = dict(youngs_pa=12.e9, density_kg_m3=720., poisson=.35,
            axial_ratio=1., radial_ratio=.092, tangential_ratio=.043,
            shear_lt=.069, shear_lr=.075, shear_rt=.011,
            loss_eta=.015, eta_exp=.15)
STEEL = dict(youngs_pa=200.e9, density_kg_m3=7800., poisson=.3,
             axial_ratio=1., radial_ratio=1., tangential_ratio=1.,
             shear_lt=.5/(1-.3), shear_lr=.5/(1-.3), shear_rt=.5/(1-.3),
             loss_eta=.0005, eta_exp=0.)
ALUMINUM = dict(youngs_pa=69.e9,)
MODE_TOLERANCE = .02  # 2%: reduced-model/truncation uncertainty
LINE_CHANNELS = 8


@dataclass
class Plate:
    material: dict
    dims: tuple
    rigid: bool = True
    orthotropic: bool = True
    edges: bool = False
    boundary: EdgeBoundary = field(init=False, repr=False)

    def __post_init__(self):
        self.boundary = EdgeBoundary(self) if self.edges else None

    @property
    def mass(self):
        return self.material["density_kg_m3"]*math.prod(self.dims)

    def rows(self):
        found = []
        for m in range(1, 6):
            for n in range(1, 6):
                found.append((self.frequency(m, n), m, n))
        found.sort()
        cutoff = found[11][0]
        return [(m, n) for hz, m, n in found if hz <= cutoff*(1+1.e-9)]

    def frequency(self, m, n):
        mat, (a, b, h) = self.material, self.dims
        if not self.orthotropic:
            speed = math.sqrt(mat["youngs_pa"]/mat["density_kg_m3"])
            scale = speed*h/math.sqrt(12*(1-mat["poisson"]**2))
            return math.pi/2*scale*((m/a)**2+(n/b)**2)
        # The rail basis uses the tangential modulus ratio in D11; this is
        # the convention that gives the documented ~755 Hz uncoupled mode.
        d11 = mat["youngs_pa"]*h**3/(12*(1-mat["poisson"]**2
                                        * mat["tangential_ratio"]))
        d22 = mat["tangential_ratio"]*d11
        d12 = mat["poisson"]*d22
        # Kirchhoff twisting uses the L/T shear ratio in the rail basis.
        d66 = mat["youngs_pa"]*mat["shear_lt"]*h**3/12
        kx, ky = m*math.pi/a, n*math.pi/b
        bending = d11*kx**4+2*(d12+2*d66)*kx**2*ky**2+d22*ky**4
        transverse = (kx*kx/mat["shear_lt"]
                      + ky*ky*mat["tangential_ratio"]/mat["shear_lr"])
        shear = 1+h*h*transverse/(12*(5/6))
        return math.sqrt(bending/(mat["density_kg_m3"]*h*shear))/(2*math.pi)

    def shape(self, points, m, n):
        uv = np.clip(.5+points[:, :2]/np.asarray(self.dims[:2]), 0., 1.)
        return np.sin(m*math.pi*uv[:, 0])*np.sin(n*math.pi*uv[:, 1])

    def coordinate_map(self, points):
        columns = []
        if self.rigid:
            mass = self.mass
            tilt = math.sqrt(mass/3)
            columns = [np.full(len(points), 1/math.sqrt(mass)),
                       2*points[:, 0]/(self.dims[0]*tilt),
                       2*points[:, 1]/(self.dims[1]*tilt)]
        modal_mass = self.mass/4
        columns += [self.shape(points, m, n)/math.sqrt(modal_mass)
                    for m, n in self.rows()]
        if self.boundary is not None:
            return np.column_stack(columns+[self.boundary.maps(points)])
        return np.column_stack(columns)

    @property
    def size(self):
        edges = 4 if self.boundary is not None else 0
        return (3 if self.rigid else 0)+len(self.rows())+edges

    def matrices(self):
        rigid = [0.]*(3 if self.rigid else 0)
        bending = [2*math.pi*self.frequency(m, n) for m, n in self.rows()]
        stiffness = np.diag(np.array(rigid+bending)**2)
        if self.boundary is None:
            return stiffness, np.eye(len(stiffness))
        size = len(stiffness)
        offset = size-len(self.rows())
        mass = np.eye(size+4)
        mass[offset:size, size:] = self.boundary.coupling
        mass[size:, offset:size] = self.boundary.coupling.T
        mass[size:, size:] = self.boundary.mass
        stiffness = np.pad(stiffness, ((0, 4), (0, 4)))
        stiffness[size:, size:] = self.boundary.stiffness
        return stiffness, mass


def line_points(x, y, width):
    offsets = (np.arange(LINE_CHANNELS)+.5)/LINE_CHANNELS-.5
    return np.column_stack((np.full(LINE_CHANNELS, x), y+offsets*width))


def hertz_stiffness(mat, width, thickness, radius, preload):
    """Whole-line Hertz stiffness in N/m, independent of the compiler."""
    radial = mat["youngs_pa"]*mat["radial_ratio"]/(1-mat["poisson"]**2
                                                  * mat["radial_ratio"])
    half_width = math.sqrt(4*preload*radius/(math.pi*radial*width))
    return math.pi*width*radial/(2*math.log1p(4*thickness/half_width))


@dataclass
class Assembly:
    plates: tuple
    size: int

    def block(self, index):
        start = sum(plate.size for plate in self.plates[:index])
        return slice(start, start+self.plates[index].size)

    def add_line(self, stiffness, first, second, x, width, offset=0.):
        points_a = line_points(x, 0., width)
        points_b = line_points(x, offset, width)
        delta = np.zeros((LINE_CHANNELS, self.size))
        first_map = self.plates[first].coordinate_map(points_a)
        second_map = self.plates[second].coordinate_map(points_b)
        delta[:, self.block(first)] += first_map
        delta[:, self.block(second)] -= second_map
        return stiffness/LINE_CHANNELS*(delta.T @ delta)


def rail_assembly(spacing):
    slab = Plate(WOOD, (.24, .16, .018), edges=True)
    base = Plate(STEEL, (.3, .23, .008), rigid=False,
                 orthotropic=False)
    bench = Plate(WOOD, (1.2, .8, .05), orthotropic=False)
    plates = (slab, base, bench)
    built = Assembly(plates, sum(p.size for p in plates))
    stiffness = np.zeros((built.size, built.size))
    mass = np.zeros_like(stiffness)
    for index, plate in enumerate(plates):
        block_k, block_m = plate.matrices()
        block = built.block(index)
        stiffness[block, block] = block_k
        mass[block, block] = block_m
    stiffness += line_couplings(built, spacing)+bench_legs(built)
    return built, stiffness, mass


def line_couplings(built, spacing):
    matrix = np.zeros((built.size, built.size))
    slab, base, _ = built.plates
    for x in (-spacing/2, spacing/2):
        upper = hertz_stiffness(WOOD, .16, .018, .008, slab.mass*9.81/2)
        lower = hertz_stiffness(base.material, .16, .008, .008,
                                (.44928+4.87)*9.81/2)
        matrix += built.add_line(upper, 0, 1, x, .16)
        matrix += built.add_line(lower, 1, 2, x, .16, offset=.1)
    return matrix


def bench_legs(built):
    matrix = np.zeros((built.size, built.size))
    leg_k = ALUMINUM["youngs_pa"]*.027**2/.737
    for x in (-.41*1.2, .41*1.2):
        for y in (-.42*.8, .42*.8):
            mapping = built.plates[2].coordinate_map(np.array([[x, y, 0.]]))[0]
            delta = np.zeros(built.size)
            delta[built.block(2)] = mapping
            matrix += leg_k*np.outer(delta, delta)
    return matrix


def _edge_count(plate):
    return 4 if plate.boundary is not None else 0


def _rigid_name(plate, local):
    if plate.rigid and local < 3:
        return ("heave", "tilt_x", "tilt_y")[local]
    return None


def _coordinate_name(plate, local):
    name = _rigid_name(plate, local)
    if name is not None:
        return name
    return "bend" if local < plate.size-_edge_count(plate) else "edge"


def reference_modes(spacing):
    """Return (Hz, labels, slab bending participation) independently."""
    built, stiffness, mass = rail_assembly(spacing)
    values, vectors = eigh(stiffness, mass)
    keep = values > (2*math.pi*20)**2
    values, vectors = values[keep], vectors[:, keep]
    labels = []
    for column in vectors.T:
        index = int(np.argmax(abs(column)))
        owner = next(i for i in range(3) if index in range(
            built.block(i).start, built.block(i).stop))
        local = index-built.block(owner).start
        name = _coordinate_name(built.plates[owner], local)
        labels.append((owner, name))
    bending = vectors[built.block(0)][3:]**2
    return np.sqrt(values)/(2*math.pi), labels, bending.sum(axis=0)


def first_coupled_hz(spacing):
    """The first audible mode of the complete three-object assembly."""
    hz, _, _ = reference_modes(spacing)
    return hz[0]


def first_slab_bending_hz(spacing):
    hz, labels, participation = reference_modes(spacing)
    candidates = [i for i, (owner, name) in enumerate(labels)
                  if owner == 0 and name in ("bend", "edge")]
    return hz[candidates[0]]


def mode_relative(measured_hz, expected_hz):
    return (measured_hz is not None
            and abs(measured_hz/expected_hz-1) <= MODE_TOLERANCE)


def modal_gamma(expected_hz):
    """Structural T60 from the documented wood loss, without radiation."""
    eta = .015*(expected_hz/250)**.15
    t60 = math.log(1000)/(math.pi*expected_hz*eta)
    return math.log(1000)/t60


def _window_target(expected, name):
    if not isinstance(expected, dict):
        return expected
    row = expected[name]
    return row["frequency_hz"] if isinstance(row, dict) else row


def _window_retention(expected, name):
    """A multi-phase tap must retain at least half its energy near the mode."""
    return 50.


def rail_window_predicate(hit, expected_hz):
    """Mode-relative body/tail retention with an excessive-decay floor."""
    levels = (hit["body"]["max_240hz_pct"],
              hit["tail"]["max_240hz_pct"], hit["tail"]["rms_dbfs"])
    if any(value is None for value in levels):
        return False
    windows = (hit["attack"], hit["body"], hit["tail"])
    tapered = hit["peak_relative_hann"]
    names = ("attack", "body", "tail")
    peaks_ok = all(mode_relative(window["spectral_peak_hz"],
                                 _window_target(expected_hz, name))
                   for name, window in zip(names, windows))
    peaks_ok &= all(mode_relative(tapered[name]["spectral_peak_hz"],
                                  _window_target(expected_hz, name))
                    for name in ("attack", "body"))
    retained = all(hit[name]["max_240hz_pct"]
                   >= _window_retention(expected_hz, name)
                   for name in ("body", "tail"))
    gamma = modal_gamma(_window_target(expected_hz, "body"))
    floor = hit["peak_dbfs"]-8.685889638*gamma*.08-32
    return peaks_ok and retained and hit["tail"]["rms_dbfs"] >= floor


def rail_decay_predicate(hit, expected_hz, *, expected_ms=None):
    """The -30 dB settling time agrees with the independent decay model."""
    drop = hit.get("drop20_db")
    if drop is None:
        drop = hit.get("drop20_from_peak_db")
    if expected_ms is None:
        expected_ms = 1000*math.log(10**1.5)/modal_gamma(expected_hz)
    return (drop is not None and drop >= 4
            and abs(hit["t30_ms"]-expected_ms) <= 25)
