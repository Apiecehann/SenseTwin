"""One-time elastic equilibrium at the settled A04 origin."""

from dataclasses import dataclass, replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.contact_field import (
    Panel, Path,
)
from .aud04_continuous_contact import measure
from .audio_publication import require


def _footprint(patch):
    a, b, c, d = patch.bounds
    if patch.disk:
        return patch.center, np.full(2, b/2)
    half = np.array([b-a, d-c])/2
    center = patch.center + [(a+b)/2, (c+d)/2, 0.]
    return center, half / np.sqrt(3.)


def _admissible(law, mean, gradient, disk):
    # Test the normal and four friction half-spaces on the whole chart.
    x, y = law.friction
    planes = np.array([[0, 0, 1], [1, 0, x], [-1, 0, x],
                       [0, 1, y], [0, -1, y]])
    slopes = planes @ gradient.T
    extent = np.sqrt(3.) * np.sum(abs(slopes), axis=1)
    if disk:
        extent = 2*np.linalg.norm(slopes, axis=1)
    require(np.all(planes @ mean >= extent),
            "inadmissible settled contact wrench")


def _gradient(arms, stiffness, moment):
    # Unit-variance in-plane coordinates diagonalize complementary energy.
    # The weighted minimum norm solution is unique on the feasible interior.
    basis = np.eye(3) * np.sqrt(stiffness)
    torque = np.cross(arms[:, None], basis).reshape(6, 3).T
    dual = np.linalg.solve(torque @ torque.T, moment)
    return (torque.T @ dual).reshape(2, 3) * np.sqrt(stiffness)


@dataclass(frozen=True)
class Strain:
    center: np.ndarray
    mean: np.ndarray
    gradient: np.ndarray

    def __call__(self, loc):
        return self.mean + (loc.local[1:3]-self.center[:2]) @ self.gradient


def reconstruct(patch, transform, target):
    center, scale = _footprint(patch)
    origin = transform[0] + center @ transform[1:]
    law = patch.law
    stiffness = np.array([law.shear, law.shear, law.normal])
    a, b, c, d = patch.bounds
    weight = target.duration * (b-a)*(d-c)
    mean = target.linear / weight
    moment = (target.angular - np.cross(origin, target.linear)) / weight
    gradient = _gradient(transform[1:3]*scale[:, None], stiffness, moment)
    _admissible(law, mean, gradient, patch.disk)
    slope = -gradient / stiffness / scale[:, None]
    return Strain(center, -mean/stiffness, slope)


@dataclass(frozen=True)
class Loading:
    patch: object
    transform: np.ndarray
    strain: Strain

    def trace(self, loc):
        return self.transform[1:].T @ loc.moving - loc.fixed

    def sample(self, u, v):
        loc = self.patch.location(u, v)
        xyz = loc.local @ self.transform
        imposed = np.stack((np.zeros(3), self.strain(loc)))
        modal = np.zeros((2, len(self.patch.project)))
        return Path(xyz[None], self.trace(loc), modal, imposed, np.eye(3))

    def reference(self, q):
        opening = self.patch.project @ q

        def offset(loc):
            gap = loc.local @ self.transform - self.patch.top
            return self.strain(loc) - gap - self.trace(loc) @ opening

        return offset


def _load(chart, motion, target):
    patch = chart.patch
    transform = motion.at(patch.face.body, 0.)[0]
    strain = reconstruct(patch, transform, target)
    loading = Loading(patch, transform, strain)
    # Fictitious linear ramp from zero. Its mean load is half the final
    # load. Use one acoustic tick of equivalent impulse for quadrature.
    duration = 2/48000
    panel = Panel(-duration, 0., patch.pair, patch.bounds, loading.sample)
    trial = chart.field.trial((panel,))
    result = trial.result
    force = result.integral * (2/duration)
    target.verify((replace(panel, start=-target.duration),),
                  force * target.duration)
    require(abs(result.imposed_j + result.closing_j) < 1e-10,
            "settled storage mismatch")
    trial.commit()
    chart = replace(chart, stored=result.closing_j)
    return chart, loading, patch.project.T @ force[6:-3]


def _balance(solid, load):
    free = solid.free
    system = free @ solid.k @ free + solid.fixed
    # Unloaded mechanisms have no unique displacement. Select the minimum
    # norm solution in stiffness-scaled coordinates and check all free rows.
    diagonal = system.diagonal()
    scale = np.sqrt(np.where(diagonal > 0, diagonal, 1.))
    matrix = system.toarray() / scale[:, None] / scale
    solution = np.linalg.lstsq(matrix, (free @ load)/scale, rcond=None)
    q = solution[0]/scale
    error = np.linalg.norm(free @ (solid.k @ q - load))
    require(error <= 1e-8, f"unbalanced settled structure {error:g}")
    return q


def settle(model, state, fields, motion, part):
    loads = {pair: _load(chart, motion, measure(part, pair))
             for pair, chart in fields.items()}
    force = sum((row[2] for row in loads.values()), np.zeros_like(state.q))
    q = _balance(model.solid, force)
    updated = {pair: replace(chart, reference=loading.reference(q))
               for pair, (chart, loading, _) in loads.items()}
    return replace(state, q=q), updated
