"""Compare A05 pressure after graph_reference_grid runs for 1 and 16.

Run python -m tests.envs.graph_candidate ROOT GRAPH_BENCH_DLL.
The candidate uses 16 internal steps with one contact and air solve per
audio interval. The fine reference advances all three at 768 kHz.
"""

import json
from pathlib import Path
import sys

import numpy as np

from tests.sensors.pbr_engine.graph_driven import Diagnostic
from tests.sensors.pbr_engine.graph_driven_trials import episode

from .benchmark_graph_a05 import SOURCE, SR, drive, require
from .graph_reference import load, pressure, releases


def render(lib):
    data = drive(SOURCE)
    model, nuts = episode(data, True)
    require(data["gain"] == model.tension_n_rad, "unexpected gain")
    np.testing.assert_allclose(nuts[:, :1], data["nuts"], atol=1e-18, rtol=0)
    session = Diagnostic(lib, model, data["start"], 16)
    frames = []
    worst = 0.
    for i in range(0, len(nuts), 4800):
        span = slice(i, i + 4800)
        block = session.render(nuts[span], data["tips"][span])
        audit = block.audit()
        require(audit.balanced, f"failed at {i}: {audit}")
        worst = max(worst, abs(audit.residual_j))
        frames.append(block.pressure_pa.ravel())
    require(len(frames) == 220, "expected 220 audits")
    return np.concatenate(frames), dict(
        blocks_passed=len(frames), peak_block_residual_j=worst,
    )


def grid(root, n):
    values, stats = load(root, n)
    count = len(stats["passive_j"])
    require(count == 220, "expected 220 audited reference blocks")
    return values, dict(
        blocks_passed=count,
        peak_block_residual_j=stats["peak_block_residual_j"],
    )


def report(root, candidate, audit):
    fine, refined = grid(root, 16)
    base, production = grid(root, 1)
    require(candidate.shape == (22 * SR,), "unexpected candidate length")
    starts = releases(fine)
    require(len(starts) == 4, "expected four releases")
    ref, baseline = fine[:, 0], base[:, 0]
    result = dict(
        episode="A05 seed42, shared bridge, 13 spans each, FP64",
        input="same shaft and tip samples, fine grid linearly interpolated",
        receiver_hz=SR, samples=len(candidate), block_samples=4800,
        candidate="16 force-gradient steps, contact and air at 48 kHz",
        production="48 kHz coupled solver",
        reference="768 kHz coupled solver including contact and air, "
                  "mean exterior velocity before 48 kHz receiver",
        analysis="20-22 s tail, 0.5 s Hann from fine releases, phase "
                 "relative to denominator at its A-band peak",
        release_samples=starts.tolist(),
        audits=dict(candidate=audit, production=production, fine=refined),
        candidate_vs_fine=pressure(candidate, ref, starts),
        production_vs_fine=pressure(baseline, ref, starts),
        candidate_vs_production=pressure(candidate, baseline, starts),
    )
    path = Path(__file__).with_name("graph_candidate_observations.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    report(Path(sys.argv[1]), *render(Path(sys.argv[2])))
