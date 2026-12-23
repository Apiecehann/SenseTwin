"""Sine Galerkin fields with two affine boundary lifts."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True)
class Material:
    length: float
    density: float
    tension: float
    axial: float
    bending: float
    mass: float
    spring: float
    pick: float
    drag: float = 0.


@dataclass(frozen=True)
class Drive:
    position: np.ndarray
    speed: np.ndarray
    nut: np.ndarray
    rate: np.ndarray
    acceleration: np.ndarray


class Fields:
    """Material coordinates are sine amplitudes followed by bridge travel."""

    def __init__(self, law, count, n, patch=None, normal=None):
        self.law = law
        self.count = count
        self.shape = (count, 3, n)
        self.size = count * 3 * n + 1
        self.k = np.arange(1, n + 1)*np.pi/law.length
        # Midpoint cosine rule integrates all quartic gradient products.
        points = 2*n + 1
        self.x = (np.arange(points) + .5)*law.length/points
        self.derivative = np.cos(self.x[:, None]*self.k)*self.k
        self.mass = law.density * law.length / 2
        self.left = -law.density/self.k
        self.right = self.left * (-1.)**np.arange(1, n+1)
        self.patch = np.zeros(self.size)
        if patch is None:
            return
        locations, values = patch
        projected = values @ np.sin(locations[:, None]*self.k)
        self.parts(self.patch)[0, 1:] = normal[:, None]*projected
        self.patch[-1] = normal[0] * (values @ locations) / law.length

    def parts(self, q):
        return q[..., :-1].reshape(q.shape[:-1] + self.shape)

    def matrices(self, tension):
        law = self.law
        k2 = self.k**2
        stiffness = np.empty(self.size)
        self.parts(stiffness)[:, 0] = law.axial * k2
        lateral = tension[:, None, None] + law.bending*k2
        self.parts(stiffness)[:, 1:] = lateral*k2
        stiffness *= law.length/2
        stiffness[-1] = law.spring + tension.sum()/law.length
        mass = self.mass*np.eye(self.size)
        mass[-1, -1] = law.mass + self.count*self.mass*2/3
        self.parts(mass[-1])[:, 1] = self.right
        mass[:, -1] = mass[-1]
        return mass, stiffness

    def modes(self, tension):
        mass, stiffness = self.matrices(tension)
        # Only one polarization couples through the bridge.
        j = np.flatnonzero(mass[-1])
        basis = np.eye(self.size)/np.sqrt(self.mass)
        squared = stiffness/self.mass
        squared[j], basis[np.ix_(j, j)] = eigh(
            np.diag(stiffness[j]), mass[np.ix_(j, j)]
        )
        return squared, basis, mass @ basis

    def gradients(self, q, nut):
        slopes = self.parts(q) @ self.derivative.T
        slopes[:, :, 0] += nut[:, None, None]/self.law.length
        slopes[:, :, 1] += q[:, None, -1:]/self.law.length
        strain = slopes[:, :, 0] + .5*(slopes[:, :, 1:]**2).sum(2)
        return slopes, strain

    def volume(self, q, drive, tension, rhs=None):
        law = self.law
        slopes, strain = self.gradients(q, drive.nut)
        excess = law.axial * strain
        correction = excess + (law.tension - tension[:, None])
        slopes[:, :, 0] = excess - law.axial*slopes[:, :, 0]
        slopes[:, :, 1:] *= correction[:, :, None]
        if rhs is None:
            rhs = np.zeros_like(q)
        self.parts(rhs)[:] -= slopes @ self.derivative * (
            law.length/len(self.x)
        )
        rhs[:, -1] -= slopes[:, :, 1].mean(-1).sum(-1)
        inertial = drive.acceleration + law.drag*drive.rate
        self.parts(rhs)[:, :, 0] -= inertial[:, None, None]*self.left
        return rhs, excess

    def residual(self, q, drive, tension):
        gap = drive.position - q @ self.patch
        force = self.law.pick * np.maximum(gap, 0.)
        rhs = force[:, None]*self.patch
        rhs, excess = self.volume(q, drive, tension, rhs)
        return rhs, force, gap, excess

    def kinetic(self, velocity, rate):
        v = self.parts(velocity)
        b = velocity[..., -1:]
        energy = .5*self.mass*(v**2).sum(axis=(-2, -1))
        energy += rate*(v[..., 0, :] @ self.left)
        energy += b*(v[..., 1, :] @ self.right)
        energy += self.mass/3*(rate**2 + b**2)
        return energy

    def boundary_power(self, drive, excess, v, acceleration):
        law = self.law
        inertia = acceleration + law.drag*v
        nut = self.parts(inertia)[:, :, 0] @ self.left
        nut += (drive.acceleration + law.drag*drive.rate)[:, None]*(
            self.mass * 2/3
        )
        nut += law.tension + excess.mean(-1)
        kinetic = self.kinetic(v, drive.rate[:, None]).sum(-1)
        kinetic += .5*law.mass*v[:, -1]**2
        return nut.sum(-1)*drive.rate, 2*law.drag*kinetic

    def power(self, drive, force, excess, v, acceleration):
        tuning, heat = self.boundary_power(drive, excess, v, acceleration)
        return np.column_stack((force*drive.speed, tuning, heat))

    def storage(self, q, v, drive):
        law = self.law
        _, strain = self.gradients(q[None], drive.nut)
        strings = self.kinetic(v, drive.rate[0])
        curve = self.parts(q)[:, 1:]*self.k**2
        strings += .25*law.length*law.bending*(curve**2).sum((1, 2))
        storage = strain * (law.tension + .5*law.axial*strain)
        strings += law.length*storage[0].mean(-1)
        bridge = .5*(law.mass*v[-1]**2 + law.spring*q[-1]**2)
        return strings, bridge, abs(strain).max()

    def observe(self, q, v, drive):
        strings, bridge, strain = self.storage(q, v, drive)
        gap = drive.position[0] - q @ self.patch
        force = self.law.pick*max(gap, 0.)
        energy = strings.sum() + bridge + .5*force*max(gap, 0.)
        return (v[-1], q[-1], force, energy, strings[1:].sum(),
                strain, gap)
