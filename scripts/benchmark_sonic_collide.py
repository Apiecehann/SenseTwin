"""Streaming setup or full-render benchmark for SenseTwin-Sonic-Collide-v5.

The worker consumes lazy artifact readers and ordered telemetry. It retains
scalar metrics only, validates a temporary PCM product, then publishes it
atomically. The parent samples resources and writes the final report.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

from scripts.benchmark_sonic_collide_sampling import (
    Sampler as _Sampler, gpu_sample as _gpu_sample,
)
from scripts.benchmark_sonic_collide_worker import (
    execute_worker as _execute_worker_lifecycle,
)
from scripts.benchmark_sonic_collide_artifacts import (
    sha256_file,
)
from scripts.benchmark_sonic_collide_checks import (
    acceptance as _acceptance, allowance_utilization, cache_manifest,
)
from scripts.benchmark_sonic_collide_render import (
    bounded_evidence, native_library_path, pcm_reference, render_and_validate,
    observation_ports, telemetry_audit,
)
from scripts.sonic_collide_benchmark_report import (
    resource_summary,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = ROOT / "outputs/sonic_collide_pbr_official_fixed/audio"
CAP_SECONDS = 300.0
TEMP_ROOT = Path(os.environ.get("SENSETWIN_BENCHMARK_TEMP", (
    r"C:\temp\SenseTwin\sonic-collide-benchmark" if os.name == "nt"
    else str(Path(tempfile.gettempdir()) / "SenseTwin/"
             "sonic-collide-benchmark"))))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--out", type=Path, default=(
        DEFAULT_ARTIFACTS / "benchmark.json"))
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--wav-out", type=Path, default=(
        DEFAULT_ARTIFACTS / "rendered_benchmark.wav"))
    parser.add_argument("--skip-friction-compile", action="store_true")
    parser.add_argument("--long-report", type=Path)
    parser.add_argument("--verify-determinism", action="store_true")
    parser.add_argument("--sample-interval", type=float, default=0.1)
    args = parser.parse_args(argv)
    if not 0.0 < args.sample_interval < float("inf"):
        parser.error("--sample-interval must be positive")
    return args


def _timed(stages, name, operation):
    started = time.perf_counter()
    value = operation()
    stages[name] = time.perf_counter() - started
    return value


def _compile_plan(renderer, applied, stages):
    from sensetwin.sensors.audio.pbr_engine.render.prepared import (
        prepare_source_plan,
    )
    plan = _timed(stages, "friction_source_compile_s", lambda: (
        prepare_source_plan(renderer, applied)))
    if plan is None:
        return {}
    try:
        metadata = plan.reference_metadata()
    finally:
        plan.close()
    return _compile_report(metadata)


def _compile_report(metadata):
    compile_meta = metadata.get("compile")
    return {"compile": compile_meta} if compile_meta is not None else {}


def _measure(artifacts, render, wav_out, repeat, long_report):
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        return _measure_in_root(
            Path(temporary), artifacts, render, wav_out, repeat, long_report)


def _measure_in_root(root, artifacts, render, wav_out, repeat, long_report):
    artifacts = Path(artifacts)
    from sensetwin.learning.visualization import replay_audio
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts,
    )
    from sensetwin.sensors.audio.automatic_contact_stream import (
        run_streaming_apply,
    )
    from sensetwin.runtime.telemetry.records import Record
    from sensetwin.runtime.telemetry.spool import ChunkSpool
    stages = {}
    contacts = _timed(stages, "automatic_artifact_open_s", lambda: (
        open_automatic_contacts(artifacts / "automatic_contacts.npz")))
    observation = _timed(stages, "observation_open_s", lambda: (
        replay_audio.open_observation_artifact(
            artifacts / "audio_observation.npz")))
    manifest = _timed(stages, "streaming_apply_s", lambda: run_streaming_apply(
        contacts, root / "telemetry", observation_reader=observation,
        spool_factory=ChunkSpool, record_factory=Record))
    _validate_apply(manifest)
    apply = asdict(manifest)
    result = {"stages_s": stages, "apply_manifest": apply,
              "metrics": apply["metrics"]}
    if render:
        reference_hashes = pcm_reference(long_report)
        repeat = repeat and reference_hashes is None
        wav, bindings, repeat_hash, rendered = _timed(
            stages, "streaming_render_validate_s", lambda: render_and_validate(
                root, manifest, apply, wav_out, artifacts, repeat))
        events, cache = telemetry_audit(
            apply["telemetry_root"], apply,
            observation_ports(observation.scene))
        metrics = {**apply["metrics"], **rendered["metrics"]}
        metrics["allowance_utilization"] = allowance_utilization(metrics)
        result.update(wav=wav, bindings=bindings, events_summary=events,
                      repeat_pcm_sha256=repeat_hash,
                      reference_pcm_sha256=reference_hashes,
                      cache_metrics=cache_manifest(rendered),
                      telemetry_root=str(apply["telemetry_root"]),
                      cache_checks=cache)
        result["bounded"] = bounded_evidence(
            {"peak_rss_bytes": _peak_rss_bytes()}, long_report,
            metrics, max(cache["bytes"], metrics.get("cache_bytes") or 0))
        result["metrics"] = metrics
    return result


def _validate_apply(manifest):
    _validate_clock(manifest)
    _validate_window(manifest.window)


def _validate_clock(manifest):
    if manifest.sample_rate <= 0.0 or manifest.n_samples <= 0:
        raise ValueError("streaming apply requires a positive audio clock")
    if manifest.channel_count != 2:
        raise ValueError("Sonic Collide benchmark requires stereo output")


def _validate_window(window):
    if window.get("core_s", 0.0) <= 0.0:
        raise ValueError("streaming apply requires a positive core window")
    if min(window.get("pre_roll_s", 0.0), window.get("tail_s", 0.0)) < 0:
        raise ValueError("streaming window margins must be nonnegative")


def _worker(artifacts, render, wav_out, repeat, long_report, queue):
    published = False
    try:
        result = _measure(artifacts, render, wav_out, repeat, long_report)
        payload = {"ok": True, "result": result}
    except BaseException:
        payload = {"ok": False, "error": traceback.format_exc()}
    try:
        payload["peak_rss_bytes"] = _peak_rss_bytes()
    except Exception:
        payload["peak_rss_bytes"] = None
    queue.put(payload)


def _peak_rss_bytes():
    try:
        import psutil
        return int(psutil.Process().memory_info().peak_wset)
    except Exception:
        return None


def _environment():
    versions = {}
    for name in ("numpy", "scipy", "torch", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "logical_cpus": os.cpu_count(),
            "packages": versions, "gpu_probe": _gpu_sample()}


def _single_thread_environment():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")


def _execute_worker(args, artifacts, wav_out=None, long_report=None):
    _single_thread_environment()
    os.environ["PBR_NATIVE_LIB"] = str(native_library_path(ROOT))
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_worker, args=(
        str(artifacts), args.render, str(wav_out),
        getattr(args, "verify_determinism", False),
        None if long_report is None else str(long_report), queue))
    sampler = _Sampler(process, args.sample_interval)
    return _execute_worker_lifecycle(
        process, queue, sampler, CAP_SECONDS, time.perf_counter)


def _require_artifacts(artifacts):
    for name in ("audio_observation.npz", "automatic_contacts.npz"):
        if not (artifacts / name).is_file():
            raise FileNotFoundError(artifacts / name)


def run_benchmark(args):
    artifacts = args.artifacts.resolve()
    _require_artifacts(artifacts)
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        wav_out = Path(temporary) / "rendered.wav"
        elapsed, timed_out, samples, payload = _execute_worker(
            args, artifacts, wav_out, args.long_report)
        report = _report(args, artifacts, elapsed, timed_out, samples, payload)
        if payload["ok"] and report.get("acceptance", {}).get("passed"):
            args.wav_out.parent.mkdir(parents=True, exist_ok=True)
            os.replace(wav_out, args.wav_out)
            report["wav_out"] = str(args.wav_out)
        return report


def _report(args, artifacts, elapsed, timed_out, samples, payload):
    environment = _environment()
    logical = max(environment["logical_cpus"], 1)
    peak_rss = payload.pop("peak_rss_bytes", None)
    report = {"schema": "sensetwin.sonic_collide_benchmark.v5",
              "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "artifacts": str(artifacts), "artifact_metadata": {
                  name: sha256_file(artifacts / name) for name in (
                      "audio_observation.npz", "automatic_contacts.npz")},
              "environment": environment, "cap_s": CAP_SECONDS,
              "elapsed_s": elapsed, "within_cap": not timed_out,
              "timed_out": timed_out, "render": args.render,
              "wav_out": str(args.wav_out) if args.render else None,
              "resources": resource_summary(samples, args.sample_interval,
                  logical, peak_rss, environment["gpu_probe"]), **payload}
    _complete_report(report)
    return report


def _complete_report(report):
    if not report["ok"]:
        return
    report["measured_total_s"] = sum(report["result"]["stages_s"].values())
    if report["render"]:
        report["acceptance"] = _acceptance(report["result"])


def main(argv=None):
    args = parse_args(argv)
    report = run_benchmark(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True,
                                   default=str) + "\n", encoding="utf-8")
    os.replace(temporary, args.out)
    print(json.dumps(report, sort_keys=True, default=str))
    accepted = report.get("acceptance", {}).get("passed", not args.render)
    return 0 if report["ok"] and report["within_cap"] and accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
