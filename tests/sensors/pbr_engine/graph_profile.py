"""Free decay of the dry A05 pair. Build graph_bench in Release.

Use cmake -S sensetwin/sensors/audio/pbr_engine/native -B BUILD
with -DPBR_BUILD_GRAPH_BENCH=ON, then
cmake --build BUILD --config Release --target graph_bench
Recorded on MSVC 19.52.37029 with /fp:strict.

Batch includes thread dispatch, allocation and finite checks, excluding
packing, unpacking and cross-worker equality checks. Kernel includes save.
Subnormal counts are offline FP32 casts, including for FP64 and mixed,
not observations of intermediate operands. No contact, air or radiation.

Set OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1, then run
python -m tests.sensors.pbr_engine.graph_profile path/to/graph_bench.dll
"""

import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from sensetwin.envs.sim2real_bench import empirical_a05 as empirical

from . import graph_bench as g
from . import graph_bench_trials as trials


def initial():
    _, wires, q, v = trials.build(2)
    model = empirical.settled(wires[0].preload_n, sympathetic=True)
    return model.body, model.strings, q, v


def batch(pool, workers, lib, packed, precision):
    start = perf_counter()
    jobs = [
        pool.submit(g.execute, lib, packed, 2, 4800, 1, precision)
        for _ in range(workers)
    ]
    runs = [job.result() for job in jobs]
    elapsed = perf_counter() - start
    out, _ = runs[0]
    for other, _ in runs[1:]:
        np.testing.assert_array_equal(other, out)
    return elapsed, max(inner for _, inner in runs)


def distribution(times):
    summary = trials.summary(times)
    summary.pop("seconds")
    summary["paired_speedup"] = summary.pop("speedup")
    return {key: np.round(x, 4).tolist() for key, x in summary.items()}


def throughput(lib, case, cpus):
    psutil.Process().cpu_affinity(cpus)
    packed = g.pack(*case, 1)
    workers = len(cpus)
    times = np.empty((2, 3, 15))
    with ThreadPoolExecutor(workers) as pool:
        for i in range(-1, 15):
            for p in np.roll(np.arange(3), i):
                times[:, p, i] = batch(pool, workers, lib, packed, int(p))
    rate = workers * 0.1 / np.median(times[0], axis=1)
    return dict(cpus=cpus, batch=distribution(times[0]),
                max_kernel=distribution(times[1]),
                audio_s_per_wall_s=rate.round(4).tolist())


def subnormal(value):
    magnitude = np.abs(value.astype(np.float32))
    return int(np.count_nonzero(
        (magnitude > 0) & (magnitude < np.finfo(np.float32).tiny)
    ))


def slope_squares(pos, mesh, wires):
    """Approximate y*y, z*z at saved positions, outside the kernel."""
    start = mesh.modes
    count = 0
    for wire in wires:
        stop = start + 3 * (wire.spans - 1)
        inside = pos[:, start:stop].reshape(len(pos), -1, 3)
        end = pos[:, :mesh.modes] @ wire.bridge.T
        nodes = np.concatenate((
            np.zeros_like(inside[:, :1]), inside, end[:, None]
        ), axis=1)
        slope = np.diff(nodes[:, :, 1:], axis=1) * (
            wire.spans / wire.length_m
        )
        count += subnormal(slope**2)
        start = stop
    return count


def resume(packed, last, precision):
    """Recover scaled modal state directly from Kernel.save."""
    u, data = packed
    n = len(u)
    _, _, scale, q, v = data[3:3+5*n].reshape(5, n)
    if precision == 1:
        scale = scale.astype(np.float32)
    q[:] = last[:n] * scale
    v[:] = last[n:2*n]


def decay(lib, case, precision):
    body, wires, q, v = case
    mesh = g.Mesh(body, wires)
    initial_j = mesh.stored_j(q, v)
    packed = g.pack(*case, 1)
    signal, seconds = [], []
    heat, peak = 0, 0
    for _ in range(22):
        start = perf_counter()
        raw, kernel = g.execute(lib, packed, 2, 48000, 1, precision)
        elapsed = perf_counter() - start
        resume(packed, raw[-1], precision)
        pos, vel, loss, force = g.unpack(packed[0], raw)
        signal.append(force[:, :, 2].copy())
        heat += loss[-1]
        stored = mesh.stored_j(np.r_[pos[-1], 0, 0], vel[-1])
        peak = max(peak, abs((stored + heat) / initial_j - 1))
        seconds.append([
            round(elapsed*1000, 3), round(kernel*1000, 3),
            subnormal(raw[:, mesh.ndof:2*mesh.ndof]),
            slope_squares(pos[::48], mesh, wires),
        ])
    report = dict(per_second=seconds, peak_balance_at_seconds=peak,
                  heat_over_initial=heat / initial_j)
    return report, np.concatenate(signal)


def tails(lib, case):
    psutil.Process().cpu_affinity([2])
    reference, target = decay(lib, case, 0)
    results = [reference]
    for precision in (1, 2):
        report, signal = decay(lib, case, precision)
        report["z_relative_l2_AB"] = [
            trials.relative(signal[:, i], target[:, i]) for i in range(2)
        ]
        results.append(report)
    return results


def main(path):
    lib = g.load(path)
    case = initial()
    runs = [throughput(lib, case, cpus)
            for cpus in ([2], [2, 3, 4, 5])]
    report = dict(
        cpu=platform.processor(), order=["fp64", "fp32", "mixed"],
        samples=4800, repeat=15, warmup=1, throughput=runs,
        tail_columns=["execute_ms", "kernel_ms", "velocity_subnormal_f32",
                      "estimated_slope_sq_subnormal_f32_every_48_samples"],
        decay=tails(lib, case),
    )
    output = Path(__file__).with_name("graph_profile_observations.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
