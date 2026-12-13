"""Explicit opt-in benchmark for the radiation diagonal projection."""
from __future__ import annotations

import multiprocessing
import statistics
import time

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import PI
from sensetwin.sensors.audio.pbr_engine.physics import radiation_track
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_diagonal import (
    project_aperture_diagonal_track,
)


def _peak_rss():
    import psutil
    return psutil.Process().memory_info().peak_wset


def _track(count):
    times = np.arange(count) / 1000.0
    receivers = np.column_stack((
        0.23 + 20.0 * times, np.full(count, -0.17),
        np.full(count, 0.94)))

    def moving(values):
        x = np.interp(values, times, receivers[:, 0])
        return np.stack((x, np.full_like(x, -0.17),
                         np.full_like(x, 0.94)), axis=-1)

    return receivers, moving


def _project(mode, aperture, frequencies, receivers, moving):
    if mode == "diagonal":
        return project_aperture_diagonal_track(
            aperture, frequencies, receivers, moving, 1000.0)
    full = radiation_track.project_aperture_track(
        aperture, frequencies, receivers, moving, 1000.0)
    indices = np.arange(len(frequencies))
    return full[indices, :, indices]


def _benchmark(mode, count, track, queue):
    frequencies = np.linspace(100.0, 1000.0, count)
    points = np.zeros((16, 3))
    points[:, 0] = np.linspace(-0.1, 0.1, 16)
    aperture = SurfaceAperture(
        points, np.full(16, 0.2 / 16), [(hz, 0.03) for hz in frequencies],
        lambda index, values: np.cos((index + 1) * PI * values[:, 0] / 0.2))
    receivers, moving = track(21600)
    _project(mode, aperture, frequencies, receivers, moving)
    samples = []
    checksums = []
    for _ in range(3):
        started = time.perf_counter()
        out = _project(mode, aperture, frequencies, receivers, moving)
        samples.append(time.perf_counter() - started)
        checksums.append(float(np.abs(out).sum()))
    queue.put({
        "mode": mode,
        "count": count,
        "seconds": statistics.median(samples),
        "samples": samples,
        "peak_rss": _peak_rss(),
        "checksums": checksums,
        "iterations": (count + 1) // 2,
    })


def _run_benchmark(mode, count, track):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_benchmark, args=(mode, count, track, queue))
    process.start()
    try:
        process.join(180)
        assert process.exitcode == 0
        return queue.get(timeout=5)
    finally:
        queue.close()
        if process.is_alive():
            process.terminate()
            process.join(10)


@pytest.mark.performance
@pytest.mark.serial
@pytest.mark.parametrize("count", [37, 51])
def test_diagonal_benchmark_reports_ab_metrics(count):
    pytest.importorskip("psutil")
    diagonal = _run_benchmark("diagonal", count, _track)
    full = _run_benchmark("full", count, _track)
    speedup = 1.0 - diagonal["seconds"] / full["seconds"]
    print("A/B", full, diagonal, "speedup", speedup)
    assert diagonal["checksums"] == pytest.approx(
        full["checksums"], rel=2.0e-13)
