"""Run python -m tests.envs.soundbox_refinement for the A05 spatial gate."""

from argparse import ArgumentParser
from functools import partial
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.sparse.linalg import eigsh

from sensetwin.envs.sim2real_bench import empirical_a05
from sensetwin.envs.sim2real_bench.aud05_graph import (
    geometry, reference_soundbox as soundbox,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    soundbox as reduction,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox_ritz import (
    Plates,
)

from .benchmark_graph_a05 import drive, require
from .graph_reference import peak, pressure, releases, totals, SR
from .port_accuracy import frame


def _sparse(box, cells, *, floor):
    mass, stiffness, traces, area, volume = Plates(box, cells).system(floor)
    rng = np.random.default_rng(0)
    values, modes = eigsh(
        stiffness, k=64, M=mass, sigma=0., tol=1e-11,
        v0=rng.normal(size=mass.shape[0]),
    )
    assert values[0] > 0
    assert values[-1] > (2*np.pi*1800)**2
    gram = modes.T @ (mass @ modes)
    np.testing.assert_allclose(gram, np.eye(len(values)), atol=1e-9)
    projected = traces @ modes
    return (np.sqrt(values), projected[:3], projected[3], area, volume)


def refined(cells, floor):
    box = geometry()
    with patch.object(reduction, "_dry", partial(_sparse, floor=floor)):
        return reduction.reduce_box(
            box, cells=cells, cutoff_hz=1800,
            vent_length=box.top + 1.7*box.radius, vent_decay=35.,
        )


def trajectory(box):
    with patch.object(empirical_a05, "soundbox", lambda: box):
        model, tip, nuts, tips, _ = drive(True)
    session = model.recorder(tip)
    frames = []
    residual = 0.
    for i in range(0, len(tips), 4800):
        span = slice(i, i+4800)
        block = session.render(i, nuts[span], tips[span])
        audit = block.audit()
        require(audit.balanced, f"unbalanced at {i}: {audit}")
        residual = max(residual, abs(audit.residual_j))
        frames.append(frame(block))
    require(len(frames) == 220, "incomplete spatial comparison")
    return np.vstack(frames), residual


def errors(a, b):
    stops = releases(b)
    work = totals(b)[:, 0]
    assert np.all(work != 0)
    assert len(stops) == 4
    change = totals(a)[:, 0] / work - 1
    return dict(
        pressure=pressure(a[:, 0], b[:, 0], stops),
        relative_pick_work=change.tolist(),
        release_delta_samples=(releases(a)-stops).tolist(),
    )


def run(cells, build, cutoff=1800):
    before = perf_counter()
    box = build()
    seconds = perf_counter() - before
    signal, residual = trajectory(box)
    starts = releases(signal)
    taper = np.hanning(SR//2)
    pitches = [peak(signal[i:i+len(taper), 0] * taper) for i in starts]
    return signal, dict(
        cells=cells, cutoff_hz=cutoff,
        dry_modes=len(box.modal.body.omega)-1,
        fundamental_hz=pitches, peak_block_residual_j=residual,
        release_samples=starts.tolist(),
        pick_work_j=totals(signal)[:, 0].tolist(), build_s=seconds,
    )


def report(signal, stats, previous, baseline):
    stats["previous"] = errors(previous, signal)
    stats["production"] = errors(baseline, signal)
    print(json.dumps(stats), flush=True)
    return signal


def main():
    parser = ArgumentParser()
    parser.add_argument("--bandwidth", action="store_true")
    parser.add_argument("--mass-floor", type=float, default=1e-14)
    args = parser.parse_args()
    previous, stats = run(48, soundbox)
    baseline = previous
    print(json.dumps(stats), flush=True)
    if args.bandwidth:
        for cutoff in (2300, 2800):
            build = partial(soundbox, cutoff_hz=cutoff)
            signal, stats = run(48, build, cutoff)
            previous = report(signal, stats, previous, baseline)
        return
    spatial(baseline, args.mass_floor)


def spatial(baseline, floor):
    previous = baseline
    for cells in (48, 72, 96, 120, 144, 168, 192):
        signal, stats = run(cells, partial(refined, cells, floor))
        stats["mass_floor"] = floor
        previous = report(signal, stats, previous, baseline)


if __name__ == "__main__":
    main()
