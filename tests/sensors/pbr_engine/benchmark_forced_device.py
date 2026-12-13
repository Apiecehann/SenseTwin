"""Safe end-to-end CPU/CUDA benchmark for prepared forced friction audio.

Run from the repository root with PYTHONDONTWRITEBYTECODE=1 and an isolated
WARP_CACHE_PATH. The default is one warmup plus five repeats per backend.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import platform
from statistics import median
from time import perf_counter

import numpy as np

import test_friction_parallel as parallel_tests
import test_friction_render as render_tests
from test_native_parity import _library
from sensetwin.sensors.audio.pbr_engine.render import forced_device
from sensetwin.sensors.audio.pbr_engine.render.friction_batch import (
    render_prepared,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    prepare_friction_source,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener

DEFAULT_REPEATS = 5
REPRESENTATIVE_REPEATS = 25
CALL_LIMIT_S = 60.0


def _environment(library):
    import torch
    import warp

    if not torch.cuda.is_available() or warp.get_cuda_device_count() < 1:
        raise RuntimeError("CUDA and Warp CUDA devices are required")
    return dict(
        python=platform.python_version(), numpy=np.__version__,
        torch=torch.__version__, cuda=torch.version.cuda,
        warp=warp.__version__, gpu=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        cuda_available=True,
        native_library=getattr(library, "_name", "loaded"),
    )


def _prepare():
    library = _library()
    if library is None:
        raise RuntimeError("native principled kernel not built")
    original = render_tests._radiation
    render_tests._radiation = parallel_tests._aperture_radiation
    try:
        renderer = render_tests._renderer(library)
        source = render_tests.replace(
            render_tests._source(local=True), start_s=.02, end_s=.06,
            sample_times_s=(.02, .04))
        prepared = prepare_friction_source(
            renderer, render_tests._observation((source,)),
            plans=((0., .1, render_tests._cross_plan()),))
    finally:
        render_tests._radiation = original
    return renderer, prepared, library


def _case_report(prepared):
    banks = [item for source in prepared.sources for item in source.banks]
    fixed = [bool(item.bank.radiation_source.constant_poses[0])
             for item in banks]
    if len(banks) != 2 or sorted(fixed) != [False, True]:
        raise RuntimeError("expected one fixed and one moving compiled bank")
    return dict(
        n_samples=prepared.n_samples, sample_rate_hz=48000, banks=len(banks),
        fixed_banks=sum(fixed), moving_banks=len(fixed) - sum(fixed),
        modes_per_bank=[len(item.bank.frequency_hz) for item in banks],
        groups=[item.group for item in banks],
        pose_samples=[
            [len(track) for track in item.bank.radiation_source.poses]
            for item in banks],
        source_start_s=.02, source_end_s=.06, active_listener=True,
    )


def _render(renderer, prepared, device):
    audio = np.zeros(prepared.n_samples, dtype=np.float64)
    started = perf_counter()
    render_prepared(renderer, prepared, audio, device=device)
    return audio, perf_counter() - started


def _guard(warmup_s, repeats, label):
    estimate = warmup_s * repeats
    if estimate > CALL_LIMIT_S:
        raise RuntimeError(
            f"{label} measured phase estimate {estimate:.3f}s exceeds "
            f"{CALL_LIMIT_S:.0f}s; refusing large work")


def _percentiles(values):
    ordered = sorted(values)
    p95 = ordered[max(0, math.ceil(.95 * len(ordered)) - 1)]
    return dict(p50_s=median(ordered), p95_s=p95)


def _measure(renderer, prepared, device, repeats, label):
    _, warmup_s = _render(renderer, prepared, device)
    _guard(warmup_s, repeats, label)
    outputs, wall_s = [], []
    for _ in range(repeats):
        output, elapsed = _render(renderer, prepared, device)
        if elapsed > CALL_LIMIT_S:
            raise RuntimeError(f"{label} call exceeded {CALL_LIMIT_S:.0f}s")
        outputs.append(output)
        wall_s.append(elapsed)
    return dict(
        warmup_s=warmup_s, estimated_measured_s=warmup_s * repeats,
        wall_s=wall_s, outputs=outputs, **_percentiles(wall_s),
    )


@contextmanager
def _count_device_calls():
    original = forced_device.render_banks_device
    calls = []

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(True)
        return result

    forced_device.render_banks_device = counted
    try:
        yield calls
    finally:
        forced_device.render_banks_device = original


def _comparison(cpu, gpu):
    differences = [float(np.max(np.abs(left - right)))
                   for left, right in zip(cpu["outputs"], gpu["outputs"])]
    cpu_output, gpu_output = cpu["outputs"][-1], gpu["outputs"][-1]
    cpu_finite = all(np.isfinite(value).all() for value in cpu["outputs"])
    gpu_finite = all(np.isfinite(value).all() for value in gpu["outputs"])
    return dict(
        max_abs_diff=max(differences),
        cpu_max_abs=float(np.max(np.abs(cpu_output))),
        gpu_max_abs=float(np.max(np.abs(gpu_output))),
        cpu_nonzero_samples=int(np.count_nonzero(cpu_output)),
        gpu_nonzero_samples=int(np.count_nonzero(gpu_output)),
        cpu_all_finite=bool(cpu_finite), gpu_all_finite=bool(gpu_finite),
        accuracy_contract="representative-delay approximation; not bitwise",
    )


def _public_measurement(measured):
    return {key: value for key, value in measured.items() if key != "outputs"}


def _run(repeats, representative):
    renderer, prepared, library = _prepare()
    report = dict(
        environment=_environment(library), case=_case_report(prepared))
    listener = render_tests._listener()
    token = active_listener.set(listener)
    try:
        with _count_device_calls() as calls:
            cpu = _measure(renderer, prepared, False, repeats, "CPU")
            gpu = _measure(renderer, prepared, True, repeats, "GPU")
    finally:
        active_listener.reset(token)
    comparison = _comparison(cpu, gpu)
    expected_calls = repeats + 1
    valid = all((
        len(calls) == expected_calls,
        comparison["cpu_all_finite"], comparison["gpu_all_finite"],
        comparison["cpu_nonzero_samples"] > 0,
        comparison["gpu_nonzero_samples"] > 0,
    ))
    report.update(
        status="ok" if valid else "failed", representative=representative,
        warmups_per_backend=1, repeats_per_backend=repeats,
        call_limit_s=CALL_LIMIT_S, device_calls=len(calls),
        expected_device_calls=expected_calls,
        cpu=_public_measurement(cpu), gpu=_public_measurement(gpu),
        gpu_relative_speedup=cpu["p50_s"] / gpu["p50_s"],
        comparison=comparison,
    )
    return report


def _exit_code(status):
    return 0 if status == "ok" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--representative", action="store_true",
        help="use 25 repeats per backend instead of the default 5")
    args = parser.parse_args()
    repeats = (REPRESENTATIVE_REPEATS if args.representative
               else DEFAULT_REPEATS)
    try:
        report = _run(repeats, args.representative)
    except (ImportError, RuntimeError, ValueError) as error:
        report = dict(status="failed", error=str(error))
    print(json.dumps(report, indent=2))
    return _exit_code(report["status"])


if __name__ == "__main__":
    raise SystemExit(main())
