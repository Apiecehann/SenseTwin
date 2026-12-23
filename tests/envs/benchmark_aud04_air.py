"""Compare A04's first partition on CPU and CUDA at fixed time step."""

import argparse
from time import perf_counter

import numpy as np

from sensetwin.envs.sim2real_bench import aud04_continuous as solver
from sensetwin.envs.sim2real_bench.physical_archive import replay


def _start(session, part):
    trials = []
    for level in range(3):
        t = solver.Trial(session.model, level, device=session.device)
        t.open(part)
        trials.append(t)
    return trials


def _tick(trials, reports, limits, span):
    times = []
    for trial in trials:
        start = perf_counter()
        solver._integrate(trial, *span, 2)
        times.append(perf_counter() - start)
    for r, a, b in zip(reports, trials, trials[1:]):
        r.space_peaks = solver._peaks(r.space_peaks, a, b, limits)
    return np.array(times)


def _snapshot(trial):
    solid = trial.state.solid
    return dict(
        field=np.asarray(solid.air.field), q=solid.q, v=solid.v,
        energy_j=solid.air.energy_j, work_j=trial.work,
        impulse_errors=list(trial.verify().values()),
    )


def _spatial_checks(session, reports, trials):
    for report, a, b in zip(reports, trials, trials[1:]):
        passed = solver._inspect((a, b), [report], session.limits)
        print("space and work pass", passed, "impulses", report.impulses)


def _run(drive, part, device, ticks):
    start = perf_counter()
    session = solver.build(drive, device=device)
    trials = _start(session, part)
    reports = [solver.Evidence(0., part.dt, k) for k in range(2)]
    knots = solver._knots(0., part.dt, session.rate)
    np.testing.assert_equal(len(knots), 51)
    times = np.zeros(3)
    for span in zip(knots[:ticks], knots[1:]):
        times += _tick(trials, reports, session.limits, span)
    if ticks == 50:
        _spatial_checks(session, reports, trials)
    snapshots = list(map(_snapshot, trials))
    peaks = [r.space_peaks for r in reports]
    elapsed = perf_counter() - start
    print(device, ticks, "ticks, wall s", elapsed, "steps s", times)
    print("space peaks", np.array(peaks), flush=True)
    return snapshots, np.array(peaks)


def _compare(cpu, gpu):
    a, b = cpu[1], gpu[1]
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8)
    np.testing.assert_array_equal(a.max(axis=1) <= 1, b.max(axis=1) <= 1)
    for ref, actual in zip(cpu[0], gpu[0]):
        errors = {}
        for key, value in ref.items():
            np.testing.assert_allclose(actual[key], value,
                                       rtol=1e-8, atol=1e-13)
            errors[key] = float(np.max(abs(np.subtract(actual[key], value))))
        print("max abs", errors)
        print("GPU energy J", actual["energy_j"], "work J", actual["work_j"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive")
    parser.add_argument("--startup", choices=("cpu", "cuda:0"),
                        help="measure first and repeated tick, then exit")
    args = parser.parse_args()
    with replay(args.drive) as drive:
        part = next(iter(drive)).candidates[0].motion[0]
        np.testing.assert_allclose(part.dt, 1 / 960)
        if args.startup:
            _run(drive, part, args.startup, 1)
            _run(drive, part, args.startup, 1)
            return
        for ticks in (1, 50):
            gpu = _run(drive, part, "cuda:0", ticks)
            cpu = _run(drive, part, "cpu", ticks)
            _compare(cpu, gpu)


if __name__ == "__main__":
    main()
