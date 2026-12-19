"""Unilateral rounded compliant pick at a material node."""

from dataclasses import dataclass

import numpy as np

from .string_mesh import array, require


@dataclass(frozen=True)
class Pick:
    string: int  # zero-based
    node: int  # first interior node is 1
    radius_m: float  # sum of tip and string radii
    stiffness_n_m: float
    friction: float
    slip_m_s: float  # velocity scale smoothing Coulomb slip

    def bind(self, mesh):
        require(0 <= self.string < len(mesh.nodes), "unknown string")
        nodes = mesh.nodes[self.string]
        require(1 <= self.node <= len(nodes), "invalid contact node")
        data = self.radius_m, self.stiffness_n_m, self.slip_m_s
        require((array(data, (3,)) > 0).all(), "invalid pick properties")
        require(0 <= self.friction < np.inf, "invalid friction")
        return nodes[self.node - 1]

    def compression(self, relative):
        return max(0., self.radius_m - np.linalg.norm(relative))

    def stored_j(self, relative):
        return self.stiffness_n_m * self.compression(relative)**2 / 2

    def _normal_load(self, a, b):
        c = max(0., self.radius_m - a)
        d = max(0., self.radius_m - b)
        # Secant across entry or exit, derivative limit inside.
        scale = 1.
        if max(a, b) > self.radius_m:
            scale = abs(c - d) / abs(a - b)
        return self.stiffness_n_m * (c + d) * scale / 2

    def reaction(self, old, new, dt):
        """String force and heat from relative tangential displacement."""
        a = np.linalg.norm(old)
        b = np.linalg.norm(new)
        delta = new - old
        if min(a, b) >= self.radius_m:
            square = delta @ delta
            fraction = np.clip(-old @ delta, 0., square)
            distance = np.linalg.norm(square * old + fraction * delta)
            require(distance >= square * self.radius_m,
                    "refine pick step across unresolved contact")
            return np.zeros(3), 0.
        require(np.linalg.norm(delta) < min(a, b), "refine pick step")
        normal = (new + old) / (a + b)
        unit = normal / np.linalg.norm(normal)
        tangent = delta - (unit @ delta) * unit
        load = self._normal_load(a, b)
        distance = np.linalg.norm(tangent)
        slip = tangent / np.hypot(dt * self.slip_m_s, distance)
        drag = load * self.friction * slip
        return load * normal - drag, drag @ tangent
