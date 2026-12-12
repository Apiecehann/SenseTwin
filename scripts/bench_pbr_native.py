#!/usr/bin/env python3
"""Benchmark the generic PBR ABI with prebuilt, warmed, alternating inputs.
Gate evidence applies only to the passed DLLs.
"""
from __future__ import annotations
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from typing import NamedTuple
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi

K = abi.PbrJobKind
AUDIO_RTOL, AUDIO_ATOL = 1e-9, 1e-12
ENERGY_RTOL, ENERGY_ATOL = 2e-11, 2e-12
RESIDUAL_FACTOR = 5e-12
ENERGY_FIELDS = ("out_energy", "out_input_work", "out_radiated_energy",
                 "out_nonradiative_loss", "out_balance_residual")
AUDIO_KINDS = {kind for kind in K if kind <= K.FORCED_AUDIO}
RESIDUAL_FIELDS = {"out_balance_residual": slice(None), "out_summary": [4]}
PAYLOAD_FIELDS = {
    kind: {name for name, _ in getattr(
        abi.PbrJob().data, payload[0])._fields_}
    for kind, payload in zip(abi.PbrJobKind, abi.PbrJobData._fields_)
    if kind is not K.KIND_COUNT
}
class Spec(NamedTuple):
    name: str; size: str; kind: K; fields: dict; outputs: dict
class Case(NamedTuple):
    spec: Spec; serial_job: object; tbb_job: object
    serial_outputs: dict; tbb_outputs: dict
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     allow_abbrev=False)
    parser.add_argument("--serial", type=Path, required=True,
                        help="serial pbr_principled shared library")
    parser.add_argument("--tbb", type=Path, required=True,
                        help="TBB pbr_principled shared library")
    parser.add_argument("--parallelism", type=int, choices=[8], default=8)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--out", type=Path, help="write full JSON report")
    parser.add_argument("--enforce-gate", action="store_true",
                        help="exit nonzero unless approved speed gates pass")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    return args
def load_library(path):
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if sys.platform == "win32":
        directory = os.add_dll_directory(str(path.parent))
        library = C.CDLL(str(path), winmode=0x900)
        library._search_directory = directory
    else:
        library = C.CDLL(str(path))
    return abi.NativeBatch(library)
def make_inputs(n_samples, n_modes, n_events, moving):
    rt60 = np.linspace(0.08, 0.35, n_modes)
    mass = np.linspace(0.5, 3.0, n_modes)
    gamma = np.log(1000.0) / rt60
    modes = np.column_stack((np.linspace(120.0, 12000.0, n_modes), rt60, mass,
                             np.linspace(-1.2, 1.2, n_modes)))
    phase = np.arange(n_samples)[None, :] * 0.013
    forcing = 0.2 * np.sin(phase + np.arange(n_modes)[:, None])
    times = np.linspace(0.01, 0.8, n_events) * n_samples / 48000.0
    events = np.column_stack((times, np.linspace(0.2, 1.0, n_events),
                              np.linspace(0.5, 2.0, n_events),
                              np.full(n_events, 1e6), np.zeros(n_events),
                              np.full(n_events, 1e-4)))
    common = dict(
        modes=modes, n_modes=n_modes, quad=np.linspace(-0.01, 0.01, n_modes),
        initial_q=np.linspace(0.01, 0.03, n_modes),
        initial_v=np.linspace(-0.1, 0.1, n_modes),
        radiation_resistance=0.2 * 2.0 * mass * gamma,
        forcing_tracks=forcing, drive_tracks=forcing,
        listener_real=modes[:, 3].copy(), listener_imag=modes[:, 3] * 0.01,
        listener_stride=0, events=events, n_events=n_events,
        pickup=np.ones((n_events, n_modes)),
        seating_decay=np.ones(n_samples), n_samples=n_samples,
    )
    gains = listener_gains(n_modes, n_samples) if moving else {}
    return common, gains
def listener_gains(n_modes, n_samples):
    count = n_modes * n_samples
    return dict(
        listener_real=np.linspace(0.4, 1.2, count).reshape(n_modes, n_samples),
        listener_imag=np.linspace(-0.02,0.03,count).reshape(n_modes,n_samples),
        listener_stride=n_samples,
    )
def job_fields(kind, values):
    return {name: value for name, value in values.items()
            if name in PAYLOAD_FIELDS[kind]}
def prepare_pulses(batch, common):
    outputs = {"out_pulses": (common["n_events"], 2048),
               "out_derivatives": (common["n_events"], 2048)}
    fields = dict(common, **{name: np.empty(shape)
                             for name, shape in outputs.items()},
                  pulse_stride=2048)
    batch.run([abi.make_job(K.PREPARE_IMPACT_PULSES,
                            **job_fields(K.PREPARE_IMPACT_PULSES, fields))])
    return fields["out_pulses"]
def audio_specs(common, gains, pulses, prefix):
    pulse_fields = dict(common, **gains, pulses=pulses, pulse_stride=2048)
    return [
        Spec(f"{prefix}_prepare", prefix.split("_")[0],
             K.PREPARE_IMPACT_PULSES, dict(common, pulse_stride=2048),
             {"out_pulses": pulses.shape, "out_derivatives": pulses.shape}),
        Spec(f"{prefix}_pulse_bank", prefix.split("_")[0], K.PULSE_BANK,
             pulse_fields, {"out_audio": (common["n_samples"],)}),
        Spec(f"{prefix}_modal_audio", prefix.split("_")[0],
             K.CONTINUOUS_BANK, dict(common, **gains),
             {"out_audio": (common["n_samples"],)}),
        Spec(f"{prefix}_forced_audio", prefix.split("_")[0],
             K.FORCED_AUDIO, dict(common, **gains),
             {"out_audio": (common["n_samples"],)}),
    ]
def energy_specs(common, prefix):
    n = common["n_samples"]
    fields = dict(common, allowance_tracks=np.full(n, 1e-6))
    full_outputs = {name: (n,) for name in ENERGY_FIELDS}
    checkpoints = np.array([0, 1, n // 2, n - 1, n], dtype=np.int32)
    return [
        # Nonzero drive: native modal-energy reference tests; forced balance:
        # FORCED_ENERGY/SUMMARY/CHECKPOINTS. Zero drive is residual-only.
        Spec(f"{prefix}_modal_energy", prefix, K.MODAL_ENERGY,
             dict(common, drive_tracks=np.zeros_like(common["drive_tracks"])),
             full_outputs),
        Spec(f"{prefix}_forced_energy", prefix, K.FORCED_ENERGY, common,
             full_outputs),
        Spec(f"{prefix}_forced_summary", prefix, K.FORCED_SUMMARY, fields,
             {"out_summary": (abi.PBR_SUMMARY_SIZE,)}),
        Spec(f"{prefix}_checkpoints", prefix, K.FORCED_CHECKPOINTS,
             dict(fields, checkpoints=checkpoints,
                  n_checkpoints=len(checkpoints)),
             {"out_summary": (abi.PBR_SUMMARY_SIZE,),
              "out_checkpoint_work": (len(checkpoints),)}),
    ]
def make_specs(serial, inputs):
    specs = []
    for size in ("large", "small"):
        common, moving = inputs[size]
        pulses = prepare_pulses(serial, common)
        specs.extend(audio_specs(common, moving, pulses, f"{size}_moving"))
        fixed = audio_specs(common, {}, pulses, f"{size}_fixed")
        specs.extend(fixed[1:3])
        specs.extend(energy_specs(common, size))
    return specs
def instantiate(spec):
    outputs = {name: np.empty(shape) for name, shape in spec.outputs.items()}
    fields = job_fields(spec.kind, dict(spec.fields, **outputs))
    return abi.make_job(spec.kind, **fields), outputs
def build_cases(specs):
    cases = []
    for spec in specs:
        serial_job, serial_out = instantiate(spec)
        tbb_job, tbb_out = instantiate(spec)
        cases.append(Case(spec, serial_job, tbb_job, serial_out, tbb_out))
    return cases
def output_diff(serial, tbb, energy):
    difference = np.abs(serial - tbb)
    denominator = np.maximum(np.abs(serial), np.abs(tbb))
    relative = np.divide(difference, denominator,
                         out=np.zeros_like(difference), where=denominator > 0)
    rtol, atol = (ENERGY_RTOL, ENERGY_ATOL) if energy else (
        AUDIO_RTOL, AUDIO_ATOL)
    return {"max_abs": float(np.max(difference, initial=0.0)),
            "max_relative": float(np.max(relative, initial=0.0)),
            "within_tolerance": bool(np.allclose(
                serial, tbb, rtol=rtol, atol=atol))}
def residual_metrics(outputs):
    scale = max(float(np.max(np.abs(value), initial=0.0))
                for value in outputs.values())
    residual = 0.0
    for name, indices in RESIDUAL_FIELDS.items():
        if name in outputs:
            value = float(np.max(np.abs(outputs[name][indices]), initial=0.0))
            residual = max(residual, value)
    return {"scale": scale, "max_residual": residual,
            "ratio": residual / max(scale, 1e-300)}
def compare_case(case):
    energy = case.spec.kind not in AUDIO_KINDS
    outputs = [output_diff(case.serial_outputs[name],
                           case.tbb_outputs[name], energy)
               for name in case.spec.outputs]
    passed = all(item["within_tolerance"] for item in outputs)
    residual = {"serial": residual_metrics(case.serial_outputs),
                "tbb": residual_metrics(case.tbb_outputs)}
    scale = max(residual["serial"]["scale"], residual["tbb"]["scale"])
    limit = RESIDUAL_FACTOR * scale
    residual.update(scale=scale, limit=limit,
                    passed=residual["serial"]["max_residual"] <= limit
                    and residual["tbb"]["max_residual"] <= limit)
    return {"max_abs": max(item["max_abs"] for item in outputs),
            "max_relative": max(item["max_relative"] for item in outputs),
            "residual": residual,
            "within_tolerance": passed and residual["passed"]}
def timed_run(batch, job, outputs):
    for values in outputs.values():
        values.fill(0.0)
    start = perf_counter_ns()
    batch.run([job])
    return perf_counter_ns() - start
def round_order(index):
    return ("serial", "tbb") if index % 2 == 0 else ("tbb", "serial")
def measure_case(case, serial, tbb, rounds):
    serial.run([case.serial_job])
    tbb.run([case.tbb_job])
    samples = {"serial": [], "tbb": []}
    batches = {"serial": serial, "tbb": tbb}
    for round_index in range(rounds):
        for label in round_order(round_index):
            job = getattr(case, f"{label}_job")
            outputs = getattr(case, f"{label}_outputs")
            samples[label].append(timed_run(batches[label], job, outputs))
    return samples
def summarize(samples):
    stats = {label: {"median_ns": float(np.median(values)),
                     "p95_ns": float(np.percentile(values, 95))}
             for label, values in samples.items()}
    stats["speedup"] = stats["serial"]["median_ns"] / stats["tbb"]["median_ns"]
    return stats
def peak_rss_bytes():
    if sys.platform != "win32":
        text = Path("/proc/self/status").read_text(encoding="utf-8")
        line = next(r for r in text.splitlines() if r.startswith("VmHWM"))
        return int(line.split()[1]) * 1024, "proc_self_status_VmHWM"
    counters = MemoryCounters()
    counters.cb = C.sizeof(counters)
    kernel = C.WinDLL("kernel32", use_last_error=True)
    psapi = C.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = C.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32]
    ok = psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                    C.byref(counters), counters.cb)
    if not ok:
        raise C.WinError(C.get_last_error())
    return int(counters.PeakWorkingSetSize), "GetProcessMemoryInfo"
class MemoryCounters(C.Structure):
    _fields_ = [("cb", C.c_uint32), ("PageFaultCount", C.c_uint32)]
    _fields_ += [(name, C.c_size_t) for name in (
        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
        "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
def benchmark(args, serial, tbb):
    inputs = {"large": make_inputs(480000, 64, 128, True),
              "small": make_inputs(4800, 1, 1, True)}
    specs = make_specs(serial, inputs)
    results = []
    for case in build_cases(specs):
        samples = measure_case(case, serial, tbb, args.rounds)
        result = dict(name=case.spec.name, size=case.spec.size,
                      kind=case.spec.kind.name, **summarize(samples),
                      **compare_case(case))
        results.append(result)
        print(f"{case.spec.name}: {result['speedup']:.3f}x "
              f"diff={result['max_abs']:.3e}", flush=True)
    return results
def gate_report(results):
    thresholds = {"large": 1.25, "small": 0.95}
    groups = {}
    for size, threshold in thresholds.items():
        speedup = float(np.median([row["speedup"] for row in results
                                   if row["size"] == size]))
        groups[size] = {"median_speedup": speedup,
                        "time_reduction": 1.0 - 1.0 / speedup,
                        "threshold": threshold, "passed": speedup >= threshold}
    return groups
def main(argv=None):
    args = parse_args(argv)
    serial, tbb = load_library(args.serial), load_library(args.tbb)
    results = benchmark(args, serial, tbb)
    rss, source = peak_rss_bytes()
    report = {"serial": str(args.serial.resolve()),
              "tbb": str(args.tbb.resolve()), "parallelism": args.parallelism,
              "rounds": args.rounds, "cases": results,
              "gate": gate_report(results), "gate_enforced": args.enforce_gate,
              "all_outputs_within_tolerance": all(
                  row["within_tolerance"] for row in results),
              "process_peak_rss_bytes": rss, "peak_rss_source": source}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False),
                            encoding="utf-8")
    print(json.dumps({"gate": report["gate"], "rss_bytes": rss,
                      "outputs_ok": report["all_outputs_within_tolerance"]}))
    gates_pass = all(group["passed"] for group in report["gate"].values())
    failed = not report["all_outputs_within_tolerance"]
    return int(failed or (args.enforce_gate and not gates_pass))
if __name__ == "__main__":
    raise SystemExit(main())
