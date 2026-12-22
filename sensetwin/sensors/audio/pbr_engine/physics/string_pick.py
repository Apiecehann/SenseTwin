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
    progressive_m: float = 0.0  # reference depth, zero selects linear
    damping_s_m: float = 0.0  # fractional load change per closing speed

    def bind(self, mesh):
        require(0 <= self.string < len(mesh.nodes), "unknown string")
        nodes = mesh.nodes[self.string]
        self.check(len(nodes))
        return nodes[self.node - 1]

    def check(self, interior_nodes):
        require(1 <= self.node <= interior_nodes, "invalid contact node")
        data = self.radius_m, self.stiffness_n_m, self.slip_m_s
        require((array(data, (3,)) > 0).all(), "invalid pick properties")
        require(0 <= self.friction < np.inf, "invalid friction")
        extra = array((self.progressive_m, self.damping_s_m), (2,))
        require((extra >= 0).all(), "invalid pick flexure")

    def compression(self, relative):
        return max(0., self.radius_m - np.linalg.norm(relative))

    def stored_j(self, relative):
        if self.progressive_m:
            c = self.compression(relative)
            return self.stiffness_n_m * self._potential(c)
        return self.stiffness_n_m * self.compression(relative)**2 / 2

    def _potential(self, c):
        h = self.progressive_m
        if c < h:
            return c**3 / (6 * h)
        return (c*c - h*c) / 2 + h*h / 6

    def _mean(self, c, d):
        h = self.progressive_m
        if max(c, d) <= h:
            return (c*c + c*d + d*d) / (6 * h)
        if min(c, d) >= h:
            return (c + d - h) / 2
        # Split the interval at the knee to avoid cancellation.
        lo, hi = sorted((c, d))
        lower = (lo*lo + lo*h + h*h) / (6 * h)
        return ((h - lo) * lower + (hi - h) * hi / 2) / (hi - lo)

    def _normal_load(self, a, b):
        c = max(0., self.radius_m - a)
        d = max(0., self.radius_m - b)
        # Secant across entry or exit, derivative limit inside.
        scale = 1.
        if max(a, b) > self.radius_m:
            scale = abs(c - d) / abs(a - b)
        if self.progressive_m:
            return self.stiffness_n_m * self._mean(c, d) * scale
        return self.stiffness_n_m * (c + d) * scale / 2

    def reaction(self, old, new, dt):
        """String force and total contact heat."""
        force, slip, heat = self.resolve(old, new, dt)
        return force, slip + heat

    def resolve(self, old, new, dt):
        """String force, sliding heat and normal heat."""
        a = np.linalg.norm(old)
        b = np.linalg.norm(new)
        delta = new - old
        if min(a, b) >= self.radius_m:
            square = delta @ delta
            fraction = np.clip(-old @ delta, 0., square)
            distance = np.linalg.norm(square * old + fraction * delta)
            require(distance >= square * self.radius_m,
                    "refine pick step across unresolved contact")
            return np.zeros(3), 0., 0.
        require(np.linalg.norm(delta) < min(a, b), "refine pick step")
        normal = (new + old) / (a + b)
        unit = normal / np.linalg.norm(normal)
        tangent = delta - (unit @ delta) * unit
        elastic = self._normal_load(a, b)
        # normal @ delta == b - a, even during rotation.
        damping = elastic * max(-1., self.damping_s_m * (a - b) / dt)
        load = elastic + damping
        distance = np.linalg.norm(tangent)
        slip = tangent / np.hypot(dt * self.slip_m_s, distance)
        drag = load * self.friction * slip
        return load * normal - drag, drag @ tangent, damping * (a - b)
