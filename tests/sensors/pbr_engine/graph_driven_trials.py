"""Replay the trusted A05 recording with the diagnostic shared library."""

import sys
from time import perf_counter

import numpy as np

from tests.envs.benchmark_graph_a05 import (
    SOURCE, Shaft, drive, settled, trajectory,
)

from .graph_driven import Diagnostic


def episode(data, shared):
    model = settled(data["preload"], sympathetic=shared)
    shaft = Shaft(model.reference, model.tension_n_rad,
                  data["angles"], data["stride"])
    return model, trajectory(model, shaft)


def check(audit, index, failures):
    if audit.balanced:
        return failures
    if not failures:
        print("first failure", index, audit, audit.residual_j, flush=True)
    return failures+1


def replay(lib, data, shared, parts, width):
    model, nuts = episode(data, shared)
    session = Diagnostic(lib, model, data["start"], parts)
    start = perf_counter()
    peak = worst = failures = 0
    for i in range(0, len(nuts), width):
        s = slice(i, i+width)
        block = session.render(nuts[s], data["tips"][s])
        audit = block.audit()
        peak = max(peak, np.max(np.abs(block.pressure_pa)))
        worst = max(worst, abs(audit.residual_j))
        failures = check(audit, i, failures)
        if failures and parts > 1:
            break
    print(dict(strings=len(model.strings), parts=parts, width=width,
               samples=session.state.sample, seconds=perf_counter()-start,
               failed_blocks=failures, peak_pa=peak, peak_residual_j=worst),
          flush=True)


if __name__ == "__main__":
    data = drive(SOURCE)
    for parts in map(int, sys.argv[2:] or [1]):
        replay(sys.argv[1], data, True, parts, 4800)
