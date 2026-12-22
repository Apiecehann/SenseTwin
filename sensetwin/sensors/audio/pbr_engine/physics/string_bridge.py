"""Physical views of the bridge, contact and acoustic loads."""

from dataclasses import dataclass

import numpy as np

from .string_mesh import Mesh, array, require


@dataclass(frozen=True)
class Load:
    """One cavity or exterior state and its signed normal body traces."""

    state: object
    trace: np.ndarray


@dataclass(frozen=True)
class Interval:
    pick_force_n: np.ndarray  # force on string
    tuning_force_n: np.ndarray  # actuator effort, positive for take-up
    body_velocity: np.ndarray  # mean generalized velocity
    pick_work_j: float
    tuning_work_j: float
    damping_j: float
    sliding_j: float
    acoustic_work_j: tuple[float, ...]  # delivered, same order as loads


class Bridge:
    """Mechanical and acoustic coordinates of a committed sample."""

    def __init__(self, body, strings, pick, tip_m, loads=()):
        self.mesh = mesh = Mesh(body, strings)
        self.q = np.zeros(len(mesh.k))
        self.v = np.zeros(mesh.ndof)
        self.pick = pick
        self.node = pick.bind(mesh)
        self.tip = array(tip_m, (3,))
        require(not pick.compression(self.tip), "initial pick overlap")
        self.loads = tuple(loads)
        unique = {id(load.state) for load in self.loads}
        require(len(unique) == len(self.loads), "duplicate acoustic state")

    @property
    def energy_j(self):
        """Mechanical storage relative to balanced static preload."""
        tip = self.pick.stored_j(self.node @ self.q - self.tip)
        return self.mesh.stored_j(self.q, self.v) + tip

    @property
    def tension_n(self):
        """Instantaneous axial force per span, ordered nut to bridge."""
        return self.mesh.tension(self.mesh.slopes(self.q))
