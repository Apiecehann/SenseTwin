"""Benchmark real F=24, T=1024, N=729 static-source moving receivers.

Run from the repository root with:
    python tests/sensors/pbr_engine/benchmark_static_geometry_warp.py
"""
from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics import (
    assembly_radiation_source,
    radiation_geometry_warp as geometry, radiation_track,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)


def _problem():
    rng = np.random.default_rng(20261213)
    frequencies = np.geomspace(80.0, 4000.0, 24)
    points = rng.uniform(-0.5, 0.5, (729, 3))
    weights = rng.uniform(0.001, 0.01, len(points))
    times = np.arange(1024, dtype=float) / 48000.0
    receivers = np.column_stack((
        0.8 * np.sin(2.0 * np.pi * times),
        1.0 + 0.1 * np.cos(2.0 * np.pi * times),
        0.3 * np.sin(np.pi * times)))
    aperture = SurfaceAperture(
        points, weights, [(float(hz), 0.03) for hz in frequencies],
        lambda index, values: np.cos((index + 1) * values[:, 0]))
    blocks = (np.eye(len(frequencies), dtype=complex),)
    source = assembly_radiation_source.AssemblyRadiationSource(
        (aperture,), np.zeros((1, 3)), blocks, frequencies,
        (np.ones(24),), (None,), 24)
    return frequencies, points, receivers, times, source


def _sampler(receivers):
    return lambda times: receivers.copy()


def _measure(function, repeats):
    started = perf_counter()
    function()
    warm_ms = (perf_counter() - started) * 1.0e3
    samples = []
    for _ in range(repeats):
        started = perf_counter()
        function()
        samples.append((perf_counter() - started) * 1.0e3)
    return warm_ms, median(samples)


def _row(label, warm_ms, wall_ms):
    print(f"{label:28s} {warm_ms:12.3f} {wall_ms:12.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    frequencies, points, receivers, times, source = _problem()
    sampler = _sampler(receivers)
    has_cuda = geometry.static_distance(
        points, receivers, times, sampler, 48000.0,
        min_elements=0) is not None
    print(f"F={len(frequencies)} T={len(times)} N={len(points)} "
          f"CUDA={has_cuda}")
    print("case                       warmup ms   median ms")
    cpu_warm, cpu_ms = _measure(
        lambda: radiation_track._retarded_distance(
            points, receivers, times, sampler, 48000.0), args.repeats)
    _row("geometry CPU solver", cpu_warm, cpu_ms)
    if not has_cuda:
        print("CUDA unavailable; GPU requests fall back to CPU.")
        return
    gpu_warm, gpu_ms = _measure(
        lambda: geometry.static_distance(
            points, receivers, times, sampler, 48000.0), args.repeats)
    _row("geometry Warp FP64", gpu_warm, gpu_ms)
    print(f"geometry speedup: {cpu_ms / gpu_ms:.2f}x")
    original_limit = geometry._MIN_GPU_ELEMENTS
    try:
        geometry._MIN_GPU_ELEMENTS = 10**30
        old_warm, old_ms = _measure(
            lambda: source.gain_track(receivers, sampler, 48000.0),
            args.repeats)
        geometry._MIN_GPU_ELEMENTS = original_limit
        new_warm, new_ms = _measure(
            lambda: source.gain_track(receivers, sampler, 48000.0),
            args.repeats)
    finally:
        geometry._MIN_GPU_ELEMENTS = original_limit
    _row("gain_track CPU geometry", old_warm, old_ms)
    _row("gain_track Warp geometry", new_warm, new_ms)
    print(f"gain_track speedup: {old_ms / new_ms:.2f}x")


if __name__ == "__main__":
    main()
