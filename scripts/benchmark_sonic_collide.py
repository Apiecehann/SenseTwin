"""Reproducible setup or full-render benchmark for SenseTwin-Sonic-Collide-v0.

Loads the existing replay artifacts, applies automatic contacts, and optionally
renders audio without stepping physics. A worker process enforces the
300-second cap while the parent samples CPU and GPU use.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback

from sensetwin.learning.visualization import replay_audio
from scripts.sonic_collide_benchmark_report import (
    acceptance as _acceptance, resource_summary, summary as _summary,
    sampling_summary as _sampling_summary)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = ROOT / "outputs/sonic_collide_pbr_official_fixed/audio"
CAP_SECONDS = 300.0

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--out", type=Path, default=(
        DEFAULT_ARTIFACTS / "benchmark.json"))
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--wav-out", type=Path, default=(
        DEFAULT_ARTIFACTS / "rendered_benchmark.wav"))
    parser.add_argument("--skip-friction-compile", action="store_true")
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
    if plan is not None:
        plan.close()


def _render_audio(renderer, applied, wav_out, stages):
    from sensetwin.learning.visualization.replay_audio import (
        _energy_audit, _event_metrics, _wav_metrics, _write_wav,
    )

    audio, metadata = _timed(
        stages, "render_spatial_48k_s", lambda: renderer.render_spatial_48k(
            applied))
    peak = _timed(stages, "write_wav_s", lambda: _write_wav(wav_out, audio))
    wav = _timed(stages, "wav_metrics_s", lambda: _wav_metrics(wav_out))
    return {"audio_shape": list(audio.shape), "peak": peak, "wav": wav,
            "events_summary": _event_metrics(applied.events,
                                             applied.duration_s),
            "energy_audit": _energy_audit(applied, metadata),
            "render_metadata": metadata}


def _measure(artifacts, skip_compile, render, wav_out):
    artifacts = Path(artifacts)
    from sensetwin.sensors.audio.automatic_contact_apply import (
        apply_automatic_contacts)
    from sensetwin.sensors.audio.automatic_contact_io import (
        load_automatic_contacts)
    stages = {}
    observation, world = _timed(
        stages, "observation_restore_s",
        lambda: replay_audio.load_observation_artifact(
            artifacts / "audio_observation.npz"))
    automatic = _timed(
        stages, "automatic_artifact_load_s", lambda: load_automatic_contacts(
            artifacts / "automatic_contacts.npz"))
    applied, diagnostics = _timed(
        stages, "automatic_contact_apply_s", lambda: apply_automatic_contacts(
            observation, automatic, world=world))
    renderer = _measure_renderer(render, skip_compile, applied, stages)
    result = {"stages_s": stages, "world": world,
              "counts": _counts(observation, applied, diagnostics)}
    if render:
        result.update(_render_audio(renderer, applied, wav_out, stages))
    return result


def _measure_renderer(render, skip_compile, applied, stages):
    if not render and skip_compile:
        return None
    renderer = _timed(stages, "renderer_init_s", lambda: (
        replay_audio._renderer(replay_audio._native_path(None))))
    if not render:
        _compile_plan(renderer, applied, stages)
    return renderer


def _counts(observation, applied, diagnostics):
    return {
        "group_objects": len(observation.group_objects),
        "restored_frames": len(observation.group_object_frames),
        "applied_frames": len(applied.group_object_frames),
        "events": len(applied.events), "friction_sources": len(
            applied.friction_sources),
        "automatic_holds": diagnostics.get("automatic_holds", 0),
        "automatic_supports": diagnostics.get("automatic_supports", 0),
    }


def _worker(artifacts, skip_compile, render, wav_out, queue):
    try:
        result = _measure(artifacts, skip_compile, render, wav_out)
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

def _gpu_sample():
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        output = subprocess.run(
            [executable, "--query-gpu=utilization.gpu,memory.used,"
             "memory.total,name", "--format=csv,noheader,nounits"], check=True,
            capture_output=True, text=True, timeout=2).stdout.splitlines()[0]
        utilization, memory, total, name = output.split(",", 3)
        return {"gpu_available": True,
                "utilization_percent": float(utilization),
                "memory_used_mib": float(memory),
                "memory_total_mib": float(total), "name": name.strip()}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None

class _Sampler:
    def __init__(self, process, interval):
        self.process = process
        self.interval = interval
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
    def start(self):
        try:
            import psutil
            self.cpu = psutil.Process(self.process.pid)
        except ImportError:
            self.cpu = None
        self.started = time.perf_counter()
        self.thread.start()
    def _cpu_sample(self):
        try:
            return self.cpu.cpu_percent()
        except Exception:
            return None
    def _memory_sample(self):
        try:
            return self.cpu.memory_info().rss
        except Exception:
            return None
    def _run(self):
        while not self.stop.is_set():
            sample = {"elapsed_s": time.perf_counter() - self.started}
            if self.cpu is not None:
                sample["cpu_percent"] = self._cpu_sample()
                sample["memory_rss_bytes"] = self._memory_sample()
            sample.update(_gpu_sample() or {"gpu_available": False})
            self.samples.append(sample)
            self.stop.wait(self.interval)
    def stop_sampling(self):
        self.stop.set()
        self.thread.join(timeout=5)
        return self.samples

def _artifact_metadata(artifacts):
    result = {}
    for name in ("audio_observation.npz", "automatic_contacts.npz"):
        path = artifacts / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result[name] = {"bytes": path.stat().st_size,
                        "sha256": digest.hexdigest()}
    return result

def _environment():
    versions = {}
    for name in ("numpy", "scipy", "torch", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "logical_cpus": (
                __import__("os").cpu_count()), "packages": versions,
            "gpu_probe": _gpu_sample()}

def _stop_worker(process):
    timed_out = process.is_alive()
    if timed_out:
        process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
    return timed_out
def _worker_payload(queue):
    try:
        return queue.get(timeout=2)
    except Exception:
        return {"ok": False, "error": "benchmark worker returned no result"}
def _execute_worker(args, artifacts):
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_worker, args=(
        str(artifacts), args.skip_friction_compile, args.render,
        str(args.wav_out), queue))
    started = time.perf_counter()
    process.start()
    sampler = _Sampler(process, args.sample_interval)
    sampler.start()
    process.join(CAP_SECONDS)
    timed_out = _stop_worker(process)
    elapsed = time.perf_counter() - started
    return elapsed, timed_out, sampler.stop_sampling(), _worker_payload(queue)
def _require_artifacts(artifacts):
    for name in ("audio_observation.npz", "automatic_contacts.npz"):
        if not (artifacts / name).is_file():
            raise FileNotFoundError(artifacts / name)
def run_benchmark(args):
    artifacts = args.artifacts.resolve()
    _require_artifacts(artifacts)
    elapsed, timed_out, samples, payload = _execute_worker(args, artifacts)
    environment = _environment()
    logical = max(environment["logical_cpus"], 1)
    peak_rss = payload.pop("peak_rss_bytes", None)
    report = {"schema": "sensetwin.sonic_collide_benchmark.v3",
              "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "artifacts": str(artifacts), "artifact_metadata": (
                  _artifact_metadata(artifacts)),
              "environment": environment, "cap_s": CAP_SECONDS,
              "elapsed_s": elapsed, "within_cap": not timed_out,
              "timed_out": timed_out, "skip_friction_compile": (
                  args.skip_friction_compile), "render": args.render,
              "wav_out": str(args.wav_out) if args.render else None,
               "resources": resource_summary(
                   samples, args.sample_interval, logical, peak_rss,
                   environment["gpu_probe"]), **payload}
    _complete_report(report, args.render)
    return report


def _complete_report(report, render):
    if not report["ok"]:
        return
    report["measured_total_s"] = sum(report["result"]["stages_s"].values())
    if render:
        report["acceptance"] = _acceptance(report["result"])

def main(argv=None):
    args = parse_args(argv)
    report = run_benchmark(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    accepted = not args.render or report.get("acceptance", {}).get("passed")
    return 0 if report["ok"] and report["within_cap"] and accepted else 1

if __name__ == "__main__":
    raise SystemExit(main())
