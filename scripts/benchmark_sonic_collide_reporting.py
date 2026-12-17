"""Scalar reports and apply-only acceptance for Sonic Collide benchmarks."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import os
import platform
import sys

from scripts.benchmark_sonic_collide_artifacts import sha256_file
from scripts.benchmark_sonic_collide_checks import acceptance
from scripts.benchmark_sonic_collide_sampling import gpu_sample
from scripts.sonic_collide_benchmark_report import resource_summary


def peak_rss_bytes():
    """Return the worker's observed peak working set when available."""
    try:
        import psutil
        return int(psutil.Process().memory_info().peak_wset)
    except Exception:
        return None


def working_set_bytes():
    """Return current worker RSS without retaining allocation history."""
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def apply_metrics(manifest):
    """Add fixed clock, warmup and resource scalars to an apply manifest."""
    metrics = manifest.metrics
    events = getattr(manifest, "event_count", metrics.get("event_count", 0))
    friction = getattr(
        manifest, "friction_chunk_count",
        metrics.get("friction_chunk_count", 0))
    working = working_set_bytes()
    metrics.update({
        "sample_count": int(manifest.n_samples),
        "working_set_bytes": working,
        "apply_peak_rss_bytes": peak_rss_bytes(),
        "apply_working_set_bytes": working,
        "warmup_complete": metrics.get("window_count", 0) >= 2,
        "record_count": events + friction,
    })
    return metrics


def render_metrics():
    """Capture render-boundary RSS and process peak through that boundary."""
    return {"render_peak_rss_bytes": peak_rss_bytes(),
            "render_working_set_bytes": working_set_bytes()}


def environment():
    """Capture package and hardware facts without benchmark payload data."""
    versions = {}
    for name in ("numpy", "scipy", "torch", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "logical_cpus": os.cpu_count(),
            "packages": versions, "gpu_probe": gpu_sample()}


def single_thread_environment():
    """Keep native math libraries within the measured worker's CPU budget."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")


def cap_seconds(args):
    """Resolve the configurable worker cap for new and legacy callers."""
    return float(getattr(args, "cap_seconds", 300.0))


def build_report(args, artifacts, elapsed, timed_out, samples, payload):
    """Build the versioned report with top-level bounded-resource evidence."""
    environment_info = environment()
    logical = max(environment_info["logical_cpus"], 1)
    peak_rss = payload.pop("peak_rss_bytes", None)
    report = {"schema": "sensetwin.sonic_collide_benchmark.v6",
              "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "artifacts": str(artifacts), "artifact_metadata": {
                  name: sha256_file(artifacts / name) for name in (
                      "audio_observation.npz", "automatic_contacts.npz")},
              "environment": environment_info, "cap_s": cap_seconds(args),
              "elapsed_s": elapsed, "within_cap": not timed_out,
              "timed_out": timed_out, "render": args.render,
              "wav_out": str(args.wav_out) if args.render else None,
              "resources": resource_summary(
                  samples, args.sample_interval, logical, peak_rss,
                  environment_info["gpu_probe"]), **payload}
    duration = getattr(args, "bounded_apply_seconds", None)
    report["bounded_apply_seconds"] = duration
    report["bounded_render_seconds"] = getattr(
        args, "bounded_render_seconds", None)
    _complete_report(report)
    return report


def _complete_report(report):
    if not report["ok"]:
        return
    report["measured_total_s"] = sum(report["result"]["stages_s"].values())
    metrics = report["result"]["metrics"]
    report["resources"].update({
        "working_set_bytes": metrics.get("working_set_bytes"),
        "warmup_complete": metrics.get("warmup_complete") is True,
    })
    if report["render"]:
        from scripts.benchmark_sonic_collide_render import provenance_evidence
        report["result"]["expected_provenance"] = provenance_evidence()
        report["acceptance"] = acceptance(report["result"], schema="v6")
        return
    report["acceptance"] = apply_acceptance(report["result"])


def apply_acceptance(result):
    """Gate apply-only evidence on clock, records, warmup and repetition."""
    manifest = result["apply_manifest"]
    metrics = result["metrics"]
    bounded = result.get("bounded_apply")
    expected = manifest["n_samples"] if bounded is None else bounded[
        "sample_count"]
    checks = {
        "positive_clock": manifest["sample_rate"] > 0 and expected > 0,
        "sample_count_exact": metrics.get("sample_count") == expected,
        "record_count_exact": metrics.get("record_count") == (
            manifest["event_count"] + manifest["friction_chunk_count"]),
        "warmup_complete": metrics.get("warmup_complete") is True,
        "repetition_complete": _repetition_complete(bounded),
    }
    return {"passed": all(checks.values()), "checks": checks,
            "policy": "v6_apply_only_bounded_evidence"}


def _repetition_complete(bounded):
    if bounded is None:
        return True
    duration = bounded["requested_duration_s"]
    cycles = bounded["repeat_count"] * bounded["cycle_duration_s"]
    return bounded["repeat_count"] >= 1 and abs(cycles - duration) <= 1e-9
