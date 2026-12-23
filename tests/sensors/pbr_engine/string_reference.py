"""Independent lumped mass chain with moving boundary and Verlet steps."""

import numpy as np

from .string_reference_case import (
    EA, EI, K, L, M, MU, NORMAL, PICK_K, RATE, SAMPLES, T, drives, footprint,
)


class Chain:
    """Cells store strain, interior nodes store curvature and inertia."""

    def __init__(self, count, spans):
        h = self.h = L / spans
        self.mass = MU * h
        self.bridge_mass = M + count * self.mass / 2
        self.q = np.zeros((count, 3, spans + 1))
        self.v = np.zeros_like(self.q)
        self.weights = footprint(np.linspace(0, L, spans + 1)) * h
        self.slope = np.empty((count, 3, spans))
        self.flux = np.empty_like(self.slope)
        self.moment = np.empty((count, 2, spans - 1))
        self.force = np.zeros_like(self.q)
        self.bridge = 0.
        self.pressure = 0.

    def stresses(self):
        s = self.slope
        np.subtract(self.q[:, :, 1:], self.q[:, :, :-1], out=s)
        s /= self.h
        u, y, z = s.transpose(1, 0, 2)
        self.strain = u + (y*y + z*z) * 0.5
        axial = self.flux[:, 0]
        axial[:] = T + EA * self.strain
        lateral = self.flux[:, 1:]
        np.multiply(s[:, 1:], axial[:, None], out=lateral)
        # Differentiate cell and nodal energies including boundary shear.
        np.subtract(s[:, 1:, 1:], s[:, 1:, :-1], out=self.moment)
        self.moment *= EI / self.h**2
        lateral[:, :, :-1] -= self.moment
        lateral[:, :, 1:] += self.moment

    def load(self, pick, nut):
        self.q[:, 0, 0] = -nut
        self.q[:, 1, -1] = self.bridge
        self.stresses()
        self.nut_force = self.flux[:, 0, 0].sum()
        self.bridge_force = -K*self.bridge - self.flux[:, 1, -1].sum()
        self.indentation = pick - NORMAL @ (self.q[0, 1:] @ self.weights)
        self.pick_force = PICK_K * max(self.indentation, 0.)
        np.subtract(self.flux[:, :, 1:], self.flux[:, :, :-1],
                    out=self.force[:, :, 1:-1])
        self.force[0, 1:] += (self.pick_force*NORMAL[:, None]
                              * self.weights)

    def kick(self, dt):
        self.v += self.force * (dt / self.mass)
        self.pressure += self.bridge_force * (dt / self.bridge_mass)

    def step(self, dt, pick, nut):
        self.kick(dt / 2)
        self.q += dt * self.v
        self.bridge += dt * self.pressure
        self.load(pick, nut)
        self.kick(dt / 2)

    def string_energy(self):
        kinetic = self.mass / 2 * (self.v**2).sum(axis=(1, 2))
        kinetic += self.mass * self.pressure**2 / 4
        stretch = (T + EA / 2 * self.strain) * self.strain
        bend = (self.moment**2).sum(axis=(1, 2)) * self.h**3 / (2*EI)
        return kinetic + self.h * stretch.sum(axis=1) + bend

    def observe(self):
        strings = self.string_energy()
        bridge = (K * self.bridge**2 + M * self.pressure**2) / 2
        pick = self.pick_force**2 / (2 * PICK_K)
        return (self.pressure, self.bridge, self.pick_force,
                strings.sum() + bridge + pick, strings[1:].sum(),
                abs(self.strain).max(), self.indentation)


def _work(force, travel):
    return np.r_[0., np.cumsum((force[1:]+force[:-1])/2 * np.diff(travel))]


def transitions(dt, gaps):
    """All zero crossings of piecewise linear compression, in seconds."""
    i = np.flatnonzero(np.diff(gaps > 0))
    return dt * (i + gaps[i] / (gaps[i] - gaps[i + 1]))


def _check_courant(chain, dt):
    axial = EA / MU
    lateral = (T + 4 * EI / chain.h**2) / MU
    if dt * np.sqrt(max(axial, lateral)) > 0.9 * chain.h:
        raise ValueError("refine time for the linear wave speeds")


def reference(case, spans, steps):
    """Return receiver-clock observations and substep contact events."""
    chain = Chain(1 + (case == "pair"), spans)
    dt = 1 / (RATE * steps)
    _check_courant(chain, dt)
    t = np.arange(1 + (SAMPLES - 1) * steps) * dt
    pick, nut = drives(case, t)
    forces = np.zeros((3, len(t)))
    records = np.zeros((7, SAMPLES))
    chain.load(pick[0], nut[0])
    records[:, 0] = chain.observe()
    forces[2, 0] = chain.indentation
    forces[1, 0] = chain.nut_force
    for i in range(1, len(t)):
        chain.step(dt, pick[i], nut[i])
        forces[:, i] = chain.pick_force, chain.nut_force, chain.indentation
        if i % steps == 0:
            records[:, i // steps] = chain.observe()
    names = ("pressure", "bridge", "force", "energy", "second_energy",
             "strain", "indentation")
    return dict(zip(names, records, strict=True), time=t[::steps],
                pick_work=_work(forces[0], pick)[::steps],
                nut_work=_work(forces[1], nut)[::steps],
                events=transitions(dt, forces[2]))
