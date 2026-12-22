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
