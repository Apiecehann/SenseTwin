"""Streaming setup or full-render benchmark for SenseTwin-Sonic-Collide-v5.

The worker consumes lazy artifact readers and ordered telemetry. It retains
scalar metrics only, validates a temporary PCM product, then publishes it
atomically. The parent samples resources and writes the final report.
"""
from __future__ import annotations

import argparse
from contextlib import suppress
from dataclasses import asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import traceback

from scripts.benchmark_sonic_collide_sampling import (
    Sampler as _Sampler,
)
from scripts.benchmark_sonic_collide_worker import (
    execute_worker as _execute_worker_lifecycle,
)
from scripts.benchmark_sonic_collide_checks import (
    allowance_utilization, cache_manifest,
)
from scripts.benchmark_sonic_collide_render import (
    bounded_evidence, native_library_path, pcm_reference, render_and_validate,
    observation_ports, telemetry_audit,
)
from scripts.benchmark_sonic_collide_reporting import (
    apply_metrics as _apply_metrics, build_report as _build_report,
    cap_seconds as _cap_seconds, environment as _environment,
    peak_rss_bytes as _peak_rss_bytes,
    render_metrics as _render_metrics,
    single_thread_environment as _single_thread_environment,
)
from scripts.benchmark_sonic_collide_repeat import (
    repeat_artifact_readers,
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
    parser.add_argument("--bounded-apply-seconds", type=float)
    parser.add_argument("--cap-seconds", type=float, default=CAP_SECONDS)
    args = parser.parse_args(argv)
    if not 0.0 < args.sample_interval < float("inf"):
        parser.error("--sample-interval must be positive")
    if not 0.0 < args.cap_seconds < float("inf"):
        parser.error("--cap-seconds must be finite and positive")
    if args.bounded_apply_seconds is not None:
        _validate_bounded_args(parser, args)
    return args


def _validate_bounded_args(parser, args):
    duration = args.bounded_apply_seconds
    if not 0.0 < duration < float("inf"):
        parser.error("--bounded-apply-seconds must be finite and positive")
    if args.render:
        parser.error("--bounded-apply-seconds is an apply-only mode")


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


def _measure(artifacts, render, wav_out, repeat, long_report,
             bounded_apply_seconds=None):
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        return _measure_in_root(
            Path(temporary), artifacts, render, wav_out, repeat, long_report,
            bounded_apply_seconds)


def _measure_in_root(root, artifacts, render, wav_out, repeat, long_report,
                      bounded_apply_seconds=None):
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
    bounded = None
    if bounded_apply_seconds is not None:
        contacts, observation, bounded = _repeat_readers(
            contacts, observation, bounded_apply_seconds, stages)
    manifest = _timed(stages, "streaming_apply_s", lambda: _run_apply(
        contacts, root / "telemetry", observation, ChunkSpool, Record,
        run_streaming_apply))
    _validate_apply(manifest)
    metrics = _apply_metrics(manifest)
    apply = asdict(manifest)
    result = {"stages_s": stages, "apply_manifest": apply,
              "metrics": metrics}
    if bounded is not None:
        result["bounded_apply"] = bounded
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
        metrics.update(_render_metrics())
        metrics["allowance_utilization"] = allowance_utilization(metrics)
        # These are per-channel PCM digests, not identifiers of render runs.
        result.update(wav=wav, bindings=bindings, events_summary=events,
                       per_channel_sha256=wav["sha256"],
                       repeat_run_sha256=repeat_hash,
                       repeat_pcm_sha256=repeat_hash,
                      reference_pcm_sha256=reference_hashes,
                      cache_metrics=cache_manifest(rendered),
                      telemetry_root=str(apply["telemetry_root"]),
                      cache_checks=cache)
        result["bounded"] = bounded_evidence(
            {"peak_rss_bytes": _peak_rss_bytes()}, long_report,
            metrics, max(cache["bytes"], metrics.get("cache_bytes") or 0),
            render_metrics=rendered["metrics"])
        result["metrics"] = metrics
    return result


def _repeat_readers(contacts, observation, duration_s, stages):
    return _timed(stages, "bounded_reader_setup_s", lambda: (
        repeat_artifact_readers(contacts, observation, duration_s)))


def _run_apply(contacts, root, observation, spool_type, record_type,
               operation):
    spools = []

    def factory(*args, **kwargs):
        spool = spool_type(*args, **kwargs)
        spools.append(spool)
        return spool

    try:
        return operation(
            contacts, root, observation_reader=observation,
            spool_factory=factory, record_factory=record_type)
    finally:
        for spool in spools:
            with suppress(Exception):
                spool.close()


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


def _worker(artifacts, render, wav_out, repeat, long_report,
            bounded_apply_seconds, queue):
    published = False
    try:
        result = _measure(
            artifacts, render, wav_out, repeat, long_report,
            bounded_apply_seconds)
        payload = {"ok": True, "result": result}
    except BaseException:
        payload = {"ok": False, "error": traceback.format_exc()}
    try:
        payload["peak_rss_bytes"] = _peak_rss_bytes()
    except Exception:
        payload["peak_rss_bytes"] = None
    queue.put(payload)


def _execute_worker(args, artifacts, wav_out=None, long_report=None):
    _single_thread_environment()
    os.environ["PBR_NATIVE_LIB"] = str(native_library_path(ROOT))
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_worker, args=(
        str(artifacts), args.render, str(wav_out),
        getattr(args, "verify_determinism", False),
        None if long_report is None else str(long_report),
        getattr(args, "bounded_apply_seconds", None), queue))
    sampler = _Sampler(process, args.sample_interval)
    return _execute_worker_lifecycle(
        process, queue, sampler, _cap_seconds(args), time.perf_counter)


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
        report = _build_report(
            args, artifacts, elapsed, timed_out, samples, payload)
        if (args.render and payload["ok"]
                and report.get("acceptance", {}).get("passed")):
            args.wav_out.parent.mkdir(parents=True, exist_ok=True)
            os.replace(wav_out, args.wav_out)
            report["wav_out"] = str(args.wav_out)
        return report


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
