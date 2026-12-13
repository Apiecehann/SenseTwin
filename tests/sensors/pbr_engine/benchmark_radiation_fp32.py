"""Bounded interleaved FP32/FP64 radiation benchmark and error audit."""
from __future__ import annotations

import argparse
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np

from benchmark_moving_geometry_warp import _problem
from benchmark_radiation_fp32_reporting import format_timing_summary
from radiation_fp32_audit import errors, impulse_causality, phase_sensitivity
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_component_device as component,
    radiation_fp32_experiment as fp32,
    radiation_geometry_device as geometry,
    radiation_readout_delay_warp as readout,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_surfaces import (
    _Surface,
)


def _percentiles(values):
    ordered = sorted(values)
    q1, q3 = np.percentile(ordered, [25, 75])
    return dict(median=median(ordered), q1=q1, q3=q3,
                iqr=q3 - q1, minimum=ordered[0], maximum=ordered[-1])


def _measure(function, warmups, repeats):
    import torch

    for _ in range(warmups):
        function()
    torch.cuda.synchronize()
    gpu_times, wall_times = [], []
    for index in range(repeats):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        started = perf_counter()
        start.record()
        value = function()
        end.record()
        end.synchronize()
        wall_times.append((perf_counter() - started) * 1000.0)
        gpu_times.append(start.elapsed_time(end))
    return dict(gpu_ms=_percentiles(gpu_times),
                wall_ms=_percentiles(wall_times),
                gpu_samples_ms=gpu_times, wall_samples_ms=wall_times,
                last=value)


def _interleaved(left, right, warmups, repeats):
    left_result = _measure(left, warmups, repeats)
    right_result = _measure(right, warmups, repeats)
    # Repeat in reversed backend order to expose order/clock bias.
    right_again = _measure(right, 1, repeats)
    left_again = _measure(left, 1, repeats)
    order_speedups = [
        first["gpu_ms"]["median"] / second["gpu_ms"]["median"]
        for first, second in ((left_result, right_result),
                              (left_again, right_again))]
    pairs = ((left_result, left_again), (right_result, right_again))
    for result, extra in pairs:
        result["gpu_ms"] = _percentiles(
            result["gpu_samples_ms"] + extra["gpu_samples_ms"])
        result["wall_ms"] = _percentiles(
            result["wall_samples_ms"] + extra["wall_samples_ms"])
        result["gpu_samples_ms"] += extra["gpu_samples_ms"]
        result["wall_samples_ms"] += extra["wall_samples_ms"]
        result["last"] = extra["last"]
        result["speedup_orders"] = order_speedups
    return left_result, right_result


def _public(result):
    return {key: value for key, value in result.items() if key != "last"}


def _geometry_call(problem, dtype):
    def call():
        args = (problem["points"], problem["receivers"], problem["times"],
                problem["receiver_at"], 48000.0, problem["geometry"])
        function = (geometry.moving_distance_device if dtype == "fp64"
                    else fp32.moving_distance_fp32)
        return function(*args)
    return call


def _motion(problem, modes, seed=712):
    rng = np.random.default_rng(seed)
    count = len(problem["times"])
    velocity = rng.normal(scale=0.1, size=(modes, count))
    accel = rng.normal(scale=2.0, size=(modes, count))
    return velocity, accel


def _tensor_motion(motion, dtype):
    import torch

    return tuple(torch.tensor(value, dtype=dtype, device="cuda")
                 for value in motion)


def _gain_call(surface, problem, block, scale, handle, motion, dtype):
    def call():
        if dtype == "fp64":
            gain = component.component_gain_device(
                surface, problem["hz"], block, scale, handle, 48000.0)
            return readout.fused_modal_readout_delayed(
                gain[:2], *motion, gain[2])
        gain = fp32.component_gain_fp32(
            surface, problem["hz"], block, scale, handle, 48000.0)
        return fp32.fused_readout_fp32(gain[:2], *motion, gain[2])
    return call


def _chain_call(surface, problem, block, scale, motion, dtype):
    def call():
        handle = _geometry_call(problem, dtype)()
        gain_call = _gain_call(
            surface, problem, block, scale, handle, motion, dtype)
        return gain_call()
    return call


def _geometry_benchmark(problem, args):
    result = _interleaved(
        _geometry_call(problem, "fp64"), _geometry_call(problem, "fp32"),
        args.warmups, args.repeats)
    handle64, handle32 = result[0]["last"], result[1]["last"]
    handle64.validate()
    handle32.validate()
    distance64 = handle64.distances.cpu().numpy()
    distance32 = handle32.distances.cpu().numpy()
    return result, handle64, handle32, distance64, distance32


def _run(args):
    import torch
    import warp

    problem = _problem(args.frequencies, args.samples, args.nodes)
    rng = np.random.default_rng(912)
    modes = args.modes
    weights = rng.uniform(0.01, 0.2, args.nodes)
    weights[1] *= -1.0
    shapes = rng.normal(size=(modes, args.nodes))
    shapes = shapes + 1j * rng.normal(size=shapes.shape)
    surface = _Surface(problem["points"], weights, shapes)
    block = rng.normal(size=(args.frequencies, modes))
    block = block + 1j * rng.normal(size=block.shape)
    scale = np.linspace(0.3, 1.7, modes)
    motion = _motion(problem, modes)
    report = dict(environment=dict(python=platform.python_version(),
                  numpy=np.__version__, torch=torch.__version__,
                  cuda=torch.version.cuda, warp=warp.__version__,
                  gpu=torch.cuda.get_device_name(0),
                  capability=list(torch.cuda.get_device_capability(0))),
                  shape=dict(F=args.frequencies, S=args.samples,
                             N=args.nodes, M=modes),
                  warmups_per_backend=args.warmups,
                  repeats_per_order=args.repeats,
                  synchronization="CUDA end event after each timed call",
                  order="FP64, FP32, FP32, FP64")
    geometry_result, handle64, handle32, distance64, distance32 = (
        _geometry_benchmark(problem, args))
    report["geometry"] = dict(
        fp64=_public(geometry_result[0]), fp32=_public(geometry_result[1]),
        speedup=geometry_result[0]["gpu_ms"]["median"]
        / geometry_result[1]["gpu_ms"]["median"],
        errors=errors(distance32, distance64))
    motion64 = _tensor_motion(motion, torch.float64)
    motion32 = _tensor_motion(motion, torch.float32)
    chain_result = _interleaved(
        _chain_call(surface, problem, block, scale, motion64, "fp64"),
        _chain_call(surface, problem, block, scale, motion32, "fp32"),
        args.warmups, args.repeats)
    report["full_chain"] = dict(
        fp64=_public(chain_result[0]), fp32=_public(chain_result[1]),
        speedup=chain_result[0]["gpu_ms"]["median"]
        / chain_result[1]["gpu_ms"]["median"])
    gain_result = _interleaved(
        _gain_call(surface, problem, block, scale, handle64, motion64, "fp64"),
        _gain_call(surface, problem, block, scale, handle32, motion32, "fp32"),
        args.warmups, args.repeats)
    gain64 = component.component_gain_device(
        surface, problem["hz"], block, scale, handle64, 48000.0)
    gain32 = fp32.component_gain_fp32(
        surface, problem["hz"], block, scale, handle32, 48000.0)
    values64 = [value.cpu().numpy() for value in gain64]
    values32 = [value.cpu().numpy() for value in gain32]
    readout64 = gain_result[0]["last"].cpu().numpy()
    readout32 = gain_result[1]["last"].cpu().numpy()
    report["gain_readout"] = dict(
        fp64=_public(gain_result[0]), fp32=_public(gain_result[1]),
        speedup=gain_result[0]["gpu_ms"]["median"]
        / gain_result[1]["gpu_ms"]["median"],
        complex_gain_errors=errors(values32[0] + 1j * values32[1],
                                   values64[0] + 1j * values64[1]),
        delay_errors=errors(values32[2], values64[2]),
        readout_errors=errors(readout32, readout64),
        impulse_causality=impulse_causality(
            torch, float(values64[2][0, 0])))
    report["causality_boundaries"] = [impulse_causality(torch, 2.5)]
    report["zero_delay_policy"] = (
        "FP32 zero or underflowed delay is rejected; use FP64")
    report["phase_sensitivity"] = phase_sensitivity()
    report["tolerances"] = dict(
        geometry=dict(max_abs_m=1.0e-6, normalized_l2=1.0e-6),
        complex_gain=dict(normalized_l2=1.0e-4, max_relative_to_peak=1.0e-3),
        delay=dict(max_abs_samples=1.0e-4, normalized_l2=1.0e-6),
        readout=dict(normalized_l2=1.0e-3, max_relative_to_peak=1.0e-2),
        phase=dict(max_wrapped_error_rad=1.0e-3),
    )
    report["status"] = "ok"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequencies", type=int, default=24)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--nodes", type=int, default=729)
    parser.add_argument("--modes", type=int, default=8)
    parser.add_argument("--representative", action="store_true",
                        help="use the moving-geometry F=24, S=1024, N=729")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.representative:
        args.frequencies, args.samples, args.nodes = 24, 1024, 729
    if min(args.frequencies, args.samples, args.nodes, args.modes,
           args.warmups, args.repeats) < 1:
        parser.error("all shape and repetition counts must be positive")
    report = _run(args)
    print(format_timing_summary(report))
    print()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
