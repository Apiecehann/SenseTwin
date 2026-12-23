"""Independent Kirchhoff trial spaces for the three rail panels."""
from dataclasses import dataclass, field
from functools import cached_property
import math

import numpy as np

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


@dataclass
class Plate:
    material: dict
    dims: tuple
    rigid: bool = True
    orthotropic: bool = True
    edges: bool = False
    count: int = 12
    footprint: float = 0.
    boundary: EdgeBoundary = field(init=False, repr=False)

    def __post_init__(self):
        self.boundary = EdgeBoundary(self) if self.edges else None

    @property
    def mass(self):
        return self.material["density_kg_m3"]*math.prod(self.dims)

    @cached_property
    def _rows(self):
        size = math.ceil(3 * math.sqrt(self.count))
        axis = range(1, size + 1)
        found = sorted((self.frequency(m, n), m, n)
                       for m in axis for n in axis)
        edge = found[self.count - 1][0] * (1 + 1.e-9)
        assert min(self.frequency(size + 1, 1),
                   self.frequency(1, size + 1)) > edge
        return [(m, n) for hz, m, n in found if hz <= edge]

    def rows(self):
        return self._rows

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

    def bearing_map(self, points):
        result = self.coordinate_map(points)
        if self.footprint:
            k = np.array(self.rows()) / np.array(self.dims[:2])
            weights = np.sinc(k * self.footprint / 2)
            result[:, 3:-4] *= np.prod(weights, axis=1)
        return result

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
