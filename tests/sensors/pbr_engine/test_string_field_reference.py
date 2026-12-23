"""Independent unilateral foundation and sliders on the Verlet chain."""

import numpy as np

from tests.sensors.pbr_engine.string_reference import (
    Chain, _check_courant, transitions,
)
from tests.sensors.pbr_engine.string_reference_case import L

TIMES = np.arange(7)*5e-7
TILT = .0002
WIDTH = .001
STIFFNESS = 1e7
TAKEUP = .1
TRAVEL = .0008
PLUCK = .004
PICK = np.array([0., PLUCK+.0000205, 0.])
SPEED = np.array([2., -10., 2.])
FRICTION = np.array([[.3], [.2]])


def _weights(x):
    """Cubic nodal interpolation rows on the material chain."""
    indices = np.arange(-1, 3)
    left = np.floor(x).astype(int)
    distance = (x-left)[:, None]-indices
    values = np.empty_like(distance)
    for j in range(4):
        factors = np.delete(distance, j, axis=1)
        denominator = np.delete(indices[j]-indices, j).prod()
        values[:, j] = factors.prod(axis=1)/denominator
    return left[:, None]+indices, values


class Sliders(Chain):
    def __init__(self, spans, cells):
        super().__init__(2, spans)
        self.weights.fill(0.)
        x = np.linspace(0., 1., spans+1)
        self.q[:, 0] = TRAVEL*(x-1)
        self.v[:, 0] = TAKEUP*(x-1)
        self.v[:, 0, 0] = 0.
        self.q[0, 1] = PLUCK*np.sin(np.pi*x)
        centers = (np.arange(cells)+.5)/cells-.5
        offset = WIDTH*np.r_[centers, -.5, 0., .5]
        self.indices, self.weights_x = _weights((L/2+offset)/self.h)
        self.height = TILT*offset
        self.k = STIFFNESS*WIDTH**2/cells
        self.shear = np.zeros((2, cells))
        self.relative = self.motion(PICK)
        self.heat = self.modal = 0.
        self.pick = PICK
        self.loads = np.zeros((3, cells))
        self.load(PICK, TRAVEL)

    def motion(self, pick):
        q = self.q[0][:, self.indices]
        return (q*self.weights_x).sum(axis=2)-pick[:, None]

    def load(self, pick, nut):
        super().load(0., nut)
        relative = self.motion(pick)
        gap = -(relative[1]+self.height)
        self.monitor = gap[-3:]
        normal = self.k*np.maximum(gap[:-3], 0.)
        delta = (relative-self.relative)[:, :-3]
        slip = delta[[0, 2]]
        free = self.shear-self.k*slip
        cap = FRICTION*normal
        shear = np.clip(free, -cap, cap)
        plastic = slip+(shear-self.shear)/self.k
        self.heat -= ((shear+self.shear)*plastic).sum()/2
        loads = np.array([shear[0], normal, shear[1]])
        material = delta+(pick-self.pick)[:, None]
        self.modal += ((loads+self.loads)*material).sum()/2
        self.pick, self.loads = pick, loads
        self.storage = (loads**2).sum()/(2*self.k)
        self.relative, self.shear = relative, shear
        self.pick_power = loads.sum(axis=1) @ SPEED
        for row, force in zip(self.force[0], loads):
            weighted = force[:, None]*self.weights_x[:-3]
            np.add.at(row, self.indices[:-3], weighted)

    def row(self):
        return (self.pressure, self.bridge, self.storage, self.heat,
                self.nut_force*TAKEUP, self.pick_power,
                abs(self.strain).max(), self.string_energy()[1], self.modal)


def _integrate(dt, values):
    return np.r_[0., np.cumsum((values[1:]+values[:-1])*(dt/2))]


def chain(spans, steps, cells):
    model = Sliders(spans, cells)
    dt = TIMES[1]/steps
    _check_courant(model, dt)
    records, gaps = [model.row()], [model.monitor]
    for i in range(1, (len(TIMES)-1)*steps+1):
        t = dt*i
        model.step(dt, PICK+t*SPEED, TRAVEL+t*TAKEUP)
        records.append(model.row())
        gaps.append(model.monitor)
    names = ("pressure", "bridge", "storage", "heat", "nut_work",
             "pick_work", "strain", "second_energy", "modal")
    result = dict(zip(names, np.array(records).T, strict=True))
    for key in ("pick_work", "nut_work"):
        result[key] = _integrate(dt, result[key])
    data = {key: row[::steps] for key, row in result.items()}
    data["events"] = tuple(transitions(dt, gap) for gap in np.array(gaps).T)
    return dict(data, time=TIMES)
