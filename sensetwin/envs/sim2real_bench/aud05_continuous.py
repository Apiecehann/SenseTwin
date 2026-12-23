"""Continuous instrument binding for accepted A05 intervals."""

from dataclasses import dataclass, replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.contact_field import (
    Accuracy, ContactField, Law,
)
from sensetwin.sensors.audio.pbr_engine.physics.continuous_string import (
    Accuracy as Solve, Bank, Blade, Instrument, Material, Resolution, Session,
)

from .aud05_dispersion import preload
from .aud05_graph import continuous_box
from .aud05_law import AXIAL, BENDING, LINE_DENSITY, RADIUS, SCALE
from .aud05_sensing import ORIGIN, node_frame
from .aud05_trajectory import Trajectory


@dataclass(frozen=True)
class Grid:
    strings: Resolution
    cells: int
    spacing: float

    def finer(self):
        return Grid(self.strings.finer(), 2*self.cells, self.spacing/2)

    def probes(self, coarse):
        yield "structure", replace(self, cells=coarse.cells)
        yield "air", replace(self, spacing=coarse.spacing)
        for key, resolution in self.strings.probes(coarse.strings):
            yield key, replace(self, strings=resolution)


def _contact(blade, resolution):
    stiffness = 360./(2*blade.radius_m*blade.width_m)
    law = Law(stiffness, stiffness/2, (.14, .14))
    accuracy = Accuracy(energy_j=1e-13, seed=resolution.seed,
                        moment_order=resolution.solve.order-1)
    return ContactField(law, accuracy)


def bind(load, box, resolution, *, passive=False, dynamic=False):
    nut, frame = node_frame(0.)
    rotation = np.array([-1., -1., 1.])
    basis = rotation[:, None]*frame.T
    blade = Blade(ORIGIN+nut*rotation, .001+RADIUS, 2*RADIUS)
    saddle = blade.nut_m+SCALE*basis[:, 0]
    if not np.allclose(saddle, box.saddle_m, rtol=0., atol=1e-12):
        raise ValueError("unmatched installed saddle")
    if not 0 < load < np.inf:
        raise ValueError("invalid opening tension")
    law = Material(SCALE, LINE_DENSITY, load, AXIAL, BENDING, 0., 0., 0.,
                   drag=2.3)
    rho = LINE_DENSITY*np.array([1., 1.03][:1+int(passive)])
    bank = Bank(law, resolution.modes, [basis]*len(rho), rho)
    solver = Instrument(bank, box, blade, resolution.solve, dynamic)
    return solver, solver.initial(_contact(blade, resolution))


class Setup:
    def __init__(self, scene, *, passive=False, dynamic=False, margin=.06):
        self.trajectory = Trajectory(scene)
        self.load = preload(scene["tuning"])
        self.passive = passive
        self.dynamic = dynamic
        self.margin = margin

    def __call__(self, grid):
        domain = continuous_box(cells=grid.cells, spacing=grid.spacing,
                                margin=self.margin)
        return bind(self.load, domain, grid.strings,
                    passive=self.passive, dynamic=self.dynamic)


class Advance:
    def __init__(self, setup, grid, rate, budget, probes):
        if type(rate) is not int or rate % 30:
            raise ValueError("integer rate divisible by 30 required")
        self.rate = rate
        self.session = Session(setup, grid, rate, budget, probes)
        self.trajectory = setup.trajectory

    def trial(self, candidate):
        track = self.trajectory.partitions(candidate)
        return self.session.proposal(track, candidate.motion)

    def __call__(self, frame, emit):
        for candidate in frame.candidates:
            proposal = self.trial(candidate)
            proposal.commit(candidate.motion)
            proposal.publish(emit)


def build(drive, *, rate=192000, budget=2, grid=None, margin=.06,
          probes=None, passive=False, dynamic=False):
    """Prepare an offline observer or stage trial(candidate) before commit."""
    setup = Setup(drive.scene, margin=margin, passive=passive, dynamic=dynamic)
    if grid is None:
        grid = Grid(Resolution(32, Solve(2, 3, 1e-14), 1), 4, .025)
    if probes is None:
        # Both sides of the sounding panel and the hole centre.
        probes = ORIGIN + [[-.0174, .176, .050], [-.0174, .176, .065],
                           [0., .072, .057]]
    return Advance(setup, grid, rate, budget, probes)
