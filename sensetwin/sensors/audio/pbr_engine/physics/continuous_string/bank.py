"""Pinned fields lifted from one moving nut and a common saddle."""

from dataclasses import dataclass

import numpy as np

from .fields import Fields


@dataclass(frozen=True)
class Ends:
    nut: np.ndarray
    bridge: np.ndarray


class Bank:
    """Local frames have columns along the span and two polarizations."""

    def __init__(self, law, modes, frames, densities):
        fields = Fields(law, len(frames), modes)
        self.law = law
        self.frames = np.asarray(frames)
        if not np.allclose(self.frames.transpose(0, 2, 1) @ frames,
                           np.eye(3), atol=1e-13, rtol=0):
            raise ValueError("expected orthogonal string frames")
        self.shape = fields.shape
        self.k = fields.k
        self.d = fields.derivative
        self.axis = np.zeros((len(frames), 3))
        self.axis[0, 0] = 1.
        rho = np.asarray(densities)[:, None, None]
        if rho.shape != (len(frames), 1, 1) or not np.all(rho > 0):
            raise ValueError("one positive density per span")
        self.mass = rho*law.length/2
        self.left = -rho/self.k
        self.right = self.left*(-1.)**np.arange(1, modes+1)
        self.end_mass = self.mass[..., 0]*2/3

    def local(self, world):
        return np.einsum("...i,cij->...cj", world, self.frames)

    def world(self, local):
        return np.einsum("...cj,cij->...i", local, self.frames)

    def frequencies(self, tension):
        law = self.law
        k2 = self.k**2
        stiffness = np.empty(self.shape)
        stiffness[:, 0] = law.axial
        stiffness[:, 1:] = tension[:, None, None] + law.bending*k2
        return (stiffness*k2*law.length/(2*self.mass)).ravel()

    def gradients(self, q, ends):
        slopes = q @ self.d.T
        offset = self.local(ends.bridge)
        offset += ends.nut[:, None, None]*self.axis
        slopes += offset[..., None]/self.law.length
        strain = slopes[:, :, 0] + .5*(slopes[:, :, 1:]**2).sum(2)
        return slopes, strain

    def forces(self, q, ends, tension):
        law = self.law
        slopes, strain = self.gradients(q, ends)
        excess = law.axial*strain
        stress = slopes.copy()
        stress[:, :, 0] = excess
        stress[:, :, 1:] *= (law.tension+excess)[:, :, None]
        incremental = stress.mean(-1)
        stress[:, :, 0] -= law.axial*slopes[:, :, 0]
        stress[:, :, 1:] -= tension[:, None, None]*slopes[:, :, 1:]
        volume = -stress @ self.d*(law.length/len(self.d))
        return volume, incremental, abs(strain).max()

    def lifts(self, ends):
        a = ends.nut[:, None, None]*self.axis
        b = self.local(ends.bridge)
        return a[..., None]*self.left + b[..., None]*self.right

    def inertia(self, acc, ends):
        a = ends.nut[:, None, None]*self.axis
        b = self.local(ends.bridge)
        left = (acc*self.left).sum(-1) + self.end_mass*(a-b/2)
        right = (acc*self.right).sum(-1) + self.end_mass*(b-a/2)
        return left, right

    def kinetic(self, v, speed):
        # The actual nut displacement is minus the positive take-up.
        a = speed.nut[:, None, None]*self.axis
        b = self.local(speed.bridge)
        total = ((v*self.mass/2 + self.lifts(speed))*v).sum((-2, -1))
        total += .5*self.end_mass.T*(a*a+b*b-a*b).sum(-1)
        return total

    def energy(self, q, v, ends, speed):
        law = self.law
        _, strain = self.gradients(q, ends)
        stored = self.kinetic(v, speed)
        curve = q[:, :, 1:]*self.k**2
        stored += .25*law.length*law.bending*(curve**2).sum((-2, -1))
        stored += .5*law.axial*law.length*(strain**2).mean(-1)
        lateral = (q[:, :, 1:]*self.k)**2
        tilt = self.local(ends.bridge)[:, :, 1:]/law.length
        total = .5*lateral.sum((-2, -1)) + (tilt**2).sum(-1)
        stored += .5*law.tension*law.length*total
        stored[:, 0] += law.tension*ends.nut
        return stored
