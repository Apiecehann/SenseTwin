"""Native moving-source/posed geometry benchmark (CPU once, TBB repeats)."""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_geometry_warp as cpu,
    radiation_moving_geometry_warp as moving,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.physics.radiation import SurfaceAperture
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch

ROOT = Path(__file__).resolve().parents[3]


def _problem(frequencies, samples, nodes):
    rng = np.random.default_rng(20261213)
    hz = np.geomspace(80.0, 4000.0, frequencies)
    side = round(nodes ** (1.0 / 3.0))
    if side ** 3 == nodes:
        axis = np.linspace(-0.5, 0.5, side)
        points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1)
        points = points.reshape(-1, 3)
    else:
        points = rng.uniform(-0.5, 0.5, (nodes, 3))
    times = np.arange(samples, dtype=float) / 48000.0
    source = np.column_stack((
        -0.6 + 0.08 * np.sin(2.0 * np.pi * times),
        np.full(samples, 0.15 * np.sin(2.0 * np.pi * times), dtype=float),
        np.full(samples, 0.05 * np.cos(np.pi * times), dtype=float)))
    angles = 0.03 * np.sin(np.pi * times)
    quaternions = np.column_stack((
        np.zeros(samples), np.zeros(samples),
        np.sin(angles / 2.0), np.cos(angles / 2.0)))
    track = pose_track(np.column_stack((source, quaternions)))
    receivers = np.column_stack((
        0.8 + 0.05 * np.sin(2.0 * np.pi * times),
        1.0 + 0.1 * np.cos(2.0 * np.pi * times),
        0.3 * np.sin(np.pi * times)))

    def receiver_at(values):
        delta = np.asarray(values)[..., None] * np.array([0.05, -0.02, 0.01])
        base = np.stack((
            0.8 + 0.05 * np.sin(2.0 * np.pi * values),
            1.0 + 0.1 * np.cos(2.0 * np.pi * values),
            0.3 * np.sin(np.pi * values)), axis=-1)
        return base + delta

    receivers = receiver_at(times)
    geometry = _TrackGeometry(track, times, receivers, 48000.0)
    return dict(hz=hz, points=points, times=times, receivers=receivers,
                receiver_at=receiver_at, geometry=geometry, track=track)


def _call(function, problem):
    return function(
        problem["points"], problem["receivers"], problem["times"],
        problem["receiver_at"], 48000.0, problem["geometry"])


def _cpu(problem):
    return _call(cpu.cpu_tracked_distance, problem)


def _native(problem, batch):
    with moving.native_batch_scope(batch):
        result = _call(moving.moving_distance, problem)
    if result is None:
        raise RuntimeError("native moving_distance returned CPU fallback")
    return result


def _timed(function):
    started = perf_counter()
    value = function()
    return value, (perf_counter() - started) * 1000.0


def _shrink(samples, nodes, estimate):
    factor = min(1.0, 60_000.0 / estimate)
    return (max(2, int(samples * factor ** 0.5)),
            max(2, int(nodes * factor ** 0.5)))


def _native_batch():
    explicit = os.environ.get("PBR_NATIVE_LIB")
    path = Path(explicit) if explicit else (
        ROOT / "build/native/Release/pbr_principled.dll")
    if not path.is_file():
        raise FileNotFoundError(path)
    return NativeBatch(C.CDLL(str(path))), path


def _smoke(batch):
    problem = _problem(4, 16, 16)
    aperture = SurfaceAperture(
        problem["points"], np.full(16, 0.01),
        [(float(hz), 0.03) for hz in problem["hz"]],
        lambda index, values: np.cos((index + 1) * values[:, 0]))
    base = AssemblyRadiationSource(
        (aperture,), {}, (np.eye(4, dtype=complex),), problem["hz"],
        (np.zeros(4),), (None,), 4)
    source = PosedRadiationSource(base, problem["track"])
    started = perf_counter()
    with moving.native_batch_scope(batch):
        gain = source.gain_track(
            problem["receivers"], problem["receiver_at"], 48000.0)
    wall_ms = (perf_counter() - started) * 1000.0
    if gain.shape != (4, 16) or not np.all(np.isfinite(gain)):
        raise RuntimeError("PosedRadiationSource smoke returned invalid gains")
    return dict(F=4, S=16, N=16, wall_ms=wall_ms, shape=list(gain.shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequencies", type=int, default=4)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--representative", action="store_true",
                        help="use F=24, S=1024, N=729")
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()
    if args.representative:
        args.frequencies, args.samples, args.nodes = 24, 1024, 729
    if min(args.frequencies, args.samples, args.nodes, args.repeats) < 1:
        parser.error("F, S, N and repeats must be positive")
    batch, native_path = _native_batch()
    warm = _problem(min(args.frequencies, 4), 8, 8)
    _, warm_ms = _timed(lambda: _cpu(warm))
    _, native_warm_ms = _timed(lambda: _native(warm, batch))
    samples, nodes = args.samples, args.nodes
    estimate = warm_ms * samples * nodes / 64.0
    while estimate > 60_000.0 and samples > 2 and nodes > 2:
        samples, nodes = _shrink(samples, nodes, estimate)
        estimate = warm_ms * samples * nodes / 64.0
    report = {
        "python": platform.python_version(), "numpy": np.__version__,
        "native_library": str(native_path),
        "requested": dict(F=args.frequencies, S=args.samples, N=args.nodes),
        "measured": dict(F=args.frequencies, S=samples, N=nodes),
        "warmup": dict(S=8, N=8, cpu_ms=warm_ms,
                       native_ms=native_warm_ms),
        "estimated_cpu_s": estimate / 1000.0, "native_repeats": args.repeats,
    }
    problem = _problem(args.frequencies, samples, nodes)
    expected, cpu_ms = _timed(lambda: _cpu(problem))
    native_samples = []
    for _ in range(args.repeats):
        actual, wall_ms = _timed(lambda: _native(problem, batch))
        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
        native_samples.append(wall_ms)
    report.update(cpu_ms=cpu_ms, native_ms=native_samples,
                  native_median_ms=median(native_samples),
                  speedup=cpu_ms / median(native_samples))
    if not args.skip_smoke:
        report["gain_track_smoke"] = _smoke(batch)
    report["status"] = "ok"
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
