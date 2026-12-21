"""Run with python -m tests.sensors.pbr_engine.graph_bench_trials DLL."""

import json
import sys
from dataclasses import replace
from time import perf_counter

import numpy as np
import psutil


from sensetwin.envs.sim2real_bench import empirical_a05 as empirical

from . import graph_bench as g


def build(count, mm=1.0, spans=13):
    opening = 31.160377223130723  # tests.envs.a05_interval.prepare()
    model = empirical.nylon(opening / empirical.RATIO, progressive=True)
    wire = replace(model.driven(), spans=spans)
    strings = tuple(
        replace(wire, preload_n=opening * (1 + i / 20))
        for i in range(count)
    )
    mesh = g.Mesh(model.body, strings)
    q = np.zeros(mesh.ndof + count)
    z = np.arange(1, spans) * np.pi / spans
    q[mesh.modes+2:mesh.modes+3*(spans-1):3] = mm * 1e-3 * np.sin(z)
    return model.body, strings, q, np.zeros(mesh.ndof)


def relative(value, ref):
    return np.linalg.norm(value - ref) / np.linalg.norm(ref)


def audit(case, output):
    body, strings, q, v = case
    mesh = g.Mesh(body, strings)
    pos, speed, heat, _ = output
    h0 = mesh.stored_j(q, v)
    ids = np.linspace(0, len(pos) - 1, 64, dtype=int)
    storage = [
        mesh.stored_j(np.r_[pos[i], np.zeros(len(strings))], speed[i])
        for i in ids
    ]
    return np.max(np.abs(storage + heat[ids] - h0)) / h0


def timing(lib, count, samples, repeat):
    case = build(count)
    packed = g.pack(*case, 1)
    times = np.empty((2, 3, repeat))
    result = {}
    for i in range(-1, repeat):
        for precision in np.roll(np.arange(3), i):
            start = perf_counter()
            raw, inner = g.execute(
                lib, packed, count, samples, 1, int(precision)
            )
            elapsed = perf_counter() - start
            times[:, precision, i] = elapsed, inner
            result[precision] = raw
    print("N", count)
    compare(case, packed, result)
    return dict(batch=summary(times[0]), kernel=summary(times[1]))


def summary(times):
    rng = np.random.default_rng(42)
    ratios = times[:1] / times[1:]
    samples = rng.choice(ratios, size=(10000, times.shape[1]), axis=1)
    ci = np.percentile(np.median(samples, axis=2), [2.5, 97.5], axis=1)
    quantiles = np.percentile(times*1000, [10, 50, 90], axis=1)
    print("p10 p50 p90 ms", quantiles.round(3), "CI", ci.round(4))
    return dict(seconds=times.tolist(), p10_p50_p90_ms=quantiles.tolist(),
                speedup=np.median(ratios, axis=1).tolist(),
                paired_bootstrap_95=ci.tolist())


def compare(case, packed, result):
    ref = g.unpack(packed[0], result[0])
    for p in range(3):
        out = g.unpack(packed[0], result[p])
        print(p, "bridge_L2", relative(out[3], ref[3]),
              "balance", audit(case, out))


def convergence(lib, samples):
    case = build(2)
    ref = g.run(lib, *case, samples, 16, 0)
    for substeps in (1, 2, 4, 8):
        out = g.run(lib, *case, samples, substeps, 0)
        print(substeps, "relative L2 q v force, balance",
              *(relative(out[i], ref[i]) for i in (0, 1, 3)),
              audit(case, out))


def long_run(lib, precision):
    body, strings, q, v = build(2)
    mesh = g.Mesh(body, strings)
    initial = mesh.stored_j(q, v)
    total, peak = 0, 0
    signal = []
    start = perf_counter()
    for i in range(22):
        pos, vel, heat, force = g.run(
            lib, body, strings, q, v, 48000, 1, precision
        )
        signal.append(force[:, :, 2].copy())
        total += heat[-1]
        q = np.r_[pos[-1], np.zeros(len(strings))]
        v = vel[-1]
        energy = mesh.stored_j(q, v)
        peak = max(peak, abs((energy + total) / initial - 1))
    print(precision, "22s time, peak residual, heat/H0",
          perf_counter() - start, peak, total / initial)
    return np.concatenate(signal)


def tails(lib):
    ref = long_run(lib, 0)
    for precision in (1, 2):
        measured = long_run(lib, precision)
        print("z reactions L2 driven/passive",
              relative(measured[:, 0], ref[:, 0]),
              relative(measured[:, 1], ref[:, 1]))


def main(path, samples=4800, repeat=15):
    psutil.Process().cpu_affinity([2])
    benchmark(path, samples, repeat)
    tails(g.load(path))


def benchmark(path, samples, repeat):
    lib = g.load(path)
    convergence(lib, samples)
    observations = {}
    for count in (1, 2, 4, 8, 16):
        observations[count] = timing(lib, count, samples, repeat)
    report = dict(
        cpu=2, samples=samples, repeat=repeat, warmup=1,
        precision=["fp64", "fp32", "mixed"], observations=observations,
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1])
