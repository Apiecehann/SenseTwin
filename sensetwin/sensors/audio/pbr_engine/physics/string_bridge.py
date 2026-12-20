"""Simultaneous work-conserving bridge, contact and acoustic loads."""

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
    """Single owner of all string, structural and acoustic states."""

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

    def _system(self, dt, tuning, loads):
        mesh = self.mesh
        n, m = mesh.ndof, mesh.modes
        inertia = 2 * mesh.mass / dt
        matrix = np.diag(inertia + mesh.drag) + dt / 2 * mesh.k[:n, :n]
        matrix += mesh.resistance
        midpoint = self.q.copy()
        midpoint[n:] = (tuning + self.q[n:]) / 2
        rhs = inertia * self.v - mesh.k[:n] @ midpoint
        for trace, bias, impedance in loads:
            rhs[:m] -= trace.T @ bias
            matrix[:m, :m] += trace.T @ impedance @ trace
        return matrix, rhs

    def _trial(self, dt, tuning, tip, speed, old):
        q = np.concatenate((self.q[:len(speed)] + dt * speed, tuning))
        stress = self.mesh.correction(old, self.mesh.slopes(q))
        start = self.node @ self.q - self.tip
        end = self.node @ q - tip
        force, loss = self.pick.reaction(start, end, dt)
        return q, stress, force, loss

    def _solve(self, dt, tuning, tip, loads):
        n = self.mesh.ndof
        matrix, rhs = self._system(dt, tuning, loads)
        old = self.mesh.slopes(self.q)
        speed = np.linalg.solve(matrix, rhs)
        for _ in range(40):
            trial = self._trial(dt, tuning, tip, speed, old)
            _, stress, force, _ = trial
            contact = self.node[:, :n].T @ force
            updated = np.linalg.solve(matrix, rhs + contact - stress[:n])
            if np.max(np.abs(updated - speed)) < 1e-12:
                return speed, trial
            speed = updated
        raise ValueError("refine timestep for coupled string solve")

    def _ports(self, dt):
        result = []
        for load in self.loads:
            bias, impedance = load.state.reaction(dt)
            trace = array(load.trace, (len(bias), self.mesh.modes))
            result.append((trace, bias, impedance))
        return result

    def _advance_loads(self, body, dt, loads):
        work = []
        for load, (trace, bias, z) in zip(self.loads, loads, strict=True):
            velocity = trace @ body
            work.append(dt * velocity @ (bias + z @ velocity))
            load.state.advance(velocity, dt)
        return tuple(work)

    def advance(self, dt_s, takeup_m, tip_m):
        """Supply absolute nut travel and unloaded tip at interval end."""
        require(0 < dt_s < np.inf, "invalid timestep")
        mesh = self.mesh
        tuning = array(takeup_m, mesh.preload.shape)
        tip = array(tip_m, (3,))
        ports = self._ports(dt_s)
        speed, trial = self._solve(dt_s, tuning, tip, ports)
        q, stress, force, sliding = trial
        require((mesh.tension(mesh.slopes(q)) > 0).all(), "slack string")
        n = mesh.ndof
        effort = mesh.k[n:] @ ((self.q + q) / 2)
        effort += mesh.preload + stress[n:]
        body = speed[:mesh.modes]
        work = self._advance_loads(body, dt_s, ports)
        step = Interval(
            force, effort, body, force @ (tip - self.tip),
            effort @ (tuning - self.q[n:]),
            dt_s * mesh.drag @ (speed * speed)
            + dt_s * speed @ mesh.resistance @ speed, sliding, work,
        )
        self.q = q
        self.v = 2 * speed - self.v
        self.tip = tip
        return step
