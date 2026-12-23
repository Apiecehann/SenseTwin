"""Run both frozen references on the identical installed A05 wet trial."""

import argparse
from time import perf_counter

import numpy as np

from sensetwin.envs.sim2real_bench.aud05_continuous import (
    Grid, Resolution, Solve, bind, continuous_box,
)
from sensetwin.envs.sim2real_bench.aud05_sensing import ORIGIN, node_frame
from sensetwin.sensors.audio.pbr_engine.physics.continuous_string import (
    Drive, Session, Unresolved,
)


def trajectory(t):
    nut, frame = node_frame(0.)
    marker = ORIGIN+(nut+frame[0]*.233)*[-1., -1., 1.]+[0., 0., .00065]
    v = np.tile([-.12, .01, .04], (len(t), 1))
    return Drive(marker+t[:, None]*v, v, .0008+50*t*t, 100*t,
                 np.full(len(t), 100.))


def _ignore(air):
    pass


class Experiment(Session):
    def _run(self, initial, track, output=_ignore):
        end, rows = super()._run(initial, track, output)
        sample, = rows
        print("work J", sample.work.tolist(), "strain", sample.strain,
              "residuals J", sample.residual.tolist(),
              "pressure Pa", sample.pressure.tolist(), flush=True)
        return end, rows


def compare(dynamic, budget):
    def setup(grid):
        domain = continuous_box(cells=grid.cells, spacing=grid.spacing,
                                margin=.026)
        return bind(34., domain, grid.strings, passive=True, dynamic=dynamic)

    grid = Grid(Resolution(3, Solve(1, 2, 1e-14), 1), 3, .025)
    session = Experiment(setup, grid, 1000000, budget, [[.418, .176, .065]])
    before = session.record
    start = perf_counter()
    try:
        result = session.proposal(((0., 1e-6, trajectory),), None)
        print(result.attempts)
    except Unresolved as error:
        print(error)
    assert session.record is before
    print("dynamic", dynamic, "seconds", perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--budget", type=int, default=1)
    options = parser.parse_args()
    compare(options.dynamic, options.budget)
