"""Small host-to-device radiation contraction benchmark.

Run from the repository root with:
    python tests/sensors/pbr_engine/benchmark_radiation_warp.py
"""
from __future__ import annotations

import argparse
from statistics import median

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.radiation_warp import (
    _load_runtime, accumulate_nodes,
)


def _problem(frequency_count, sample_count, node_count, row_count, full):
    rng = np.random.default_rng(20261213)
    distances = rng.uniform(0.4, 4.0, (sample_count, node_count))
    frequencies = np.geomspace(80.0, 4000.0, frequency_count)
    weights = rng.uniform(0.001, 0.2, node_count)
    modes = rng.normal(size=(row_count, node_count))
    modes = modes + 1j * rng.normal(size=modes.shape)
    shape = ((frequency_count, sample_count, row_count) if full
             else (frequency_count, sample_count))
    return distances, frequencies, weights, modes, shape


def _once(inputs, backend):
    distances, frequencies, weights, modes, shape = inputs
    out = np.zeros(shape, dtype=complex)
    timings = {}
    limit = 0 if backend == "warp" else 10**30
    accumulate_nodes(distances, frequencies, weights, modes, out,
                     min_elements=limit, timings=timings)
    return timings


def _measure(inputs, backend, repeats):
    _once(inputs, backend)
    samples = [_once(inputs, backend) for _ in range(repeats)]
    names = ("h2d_ms", "kernel_ms", "d2h_ms", "wall_ms")
    return {name: median(sample[name] for sample in samples
                         if name in sample) for name in names
            if any(name in sample for sample in samples)}


def _metric(timings, name):
    value = timings.get(name)
    return "-" if value is None else f"{value:.4f}"


def _row(label, timings):
    print(f"{label:8s} {_metric(timings, 'h2d_ms'):>10} "
          f"{_metric(timings, 'kernel_ms'):>10} "
          f"{_metric(timings, 'd2h_ms'):>10} "
          f"{timings['wall_ms']:12.4f}")


def _report(label, inputs, repeats, has_cuda):
    print(f"\n{label}: F={len(inputs[1])} T={len(inputs[0])} "
          f"N={inputs[0].shape[1]} C={inputs[3].shape[0]}")
    print("backend   H2D ms    kernel ms   D2H ms    wall ms")
    cpu = _measure(inputs, "numpy", repeats)
    _row("numpy", cpu)
    if not has_cuda:
        print("CUDA unavailable; Warp request would use NumPy fallback.")
        return
    gpu = _measure(inputs, "warp", repeats)
    _row("warp", gpu)
    print(f"wall speedup: {cpu['wall_ms'] / gpu['wall_ms']:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequencies", type=int, default=16)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--nodes", type=int, default=256)
    parser.add_argument("--coordinates", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    has_cuda = _load_runtime() is not None
    full = _problem(args.frequencies, args.samples, args.nodes,
                    args.coordinates, True)
    diagonal = _problem(args.frequencies, args.samples, args.nodes,
                        args.frequencies, False)
    _report("full", full, args.repeats, has_cuda)
    _report("diagonal/effective", diagonal, args.repeats, has_cuda)


if __name__ == "__main__":
    main()
