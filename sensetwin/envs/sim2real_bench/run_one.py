"""Run a Bench preview, headless stress test or HDF5 collection."""
from __future__ import annotations

import argparse
from copy import copy
import json
import sys
from pathlib import Path

from sensetwin.envs.sim2real_bench import (
    all_tasks as sim26_tasks, legacy_all_tasks,
)
from sensetwin.envs.sim2real_bench.collector import collect_benchmark_dataset
from sensetwin.envs.sim2real_bench.harness import run_benchmark_task


def all_tasks():
    merged = legacy_all_tasks()
    merged.update(sim26_tasks())
    return merged


def options():
    ap = argparse.ArgumentParser(
        description="Run or collect a Sim2Real benchmark task."
    )
    ap.add_argument("task_id", help="Task identifier")
    ap.add_argument("--headless", action="store_true",
                    help="Disable OVRTX rendering for physics checks")
    ap.add_argument("--collect", action="store_true",
                    help="Collect randomized OSL HDF5 episodes")
    ap.add_argument("--episodes", type=int, default=0,
                    help="Randomized episode count (enables collection)")
    ap.add_argument("--variant", type=int, default=0,
                    help="Geometry variant for preview")
    ap.add_argument("--variants", help="Collection variants, e.g. 0,1")
    ap.add_argument("--seed", type=int, help="Random seed or base seed")
    ap.add_argument("--out-dir", type=Path, help="Custom output directory")
    ap.add_argument("--max-attempts", type=int, default=3,
                    help="Collection attempts per episode")
    ap.add_argument(
        "--tactile-type",
        choices=("xense", "gelsight", "none"),
        default="xense",
        help="Tactile hardware and GPU-Taxim model or none for bare grip",
    )
    ap.add_argument("--width", type=int, help="Camera width [px]")
    ap.add_argument(
        "--height", type=int, default=None, help="Camera height [px]"
    )
    ap.add_argument(
        "--spp",
        type=int,
        default=4,
        help="Observer samples per pixel",
    )
    ap.add_argument(
        "--samples-per-iteration",
        type=int,
        default=4,
        help="Samples one observer render step may consume",
    )
    ap.add_argument(
        "--render-mode",
        choices=("PathTracing", "RealTimePathTracing"),
        default="PathTracing",
        help="Observer render mode",
    )
    ap.add_argument(
        "--no-denoise",
        action="store_false",
        dest="denoise",
        help="Disable the observer product's denoiser",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Cap a preview at N control steps",
    )
    _audio_options(ap)
    args = ap.parse_args()
    if args.verify_a04_preview:
        _check_preview(ap, args)
    return _checked(ap, args)


def _audio_options(ap):
    from sensetwin.sensors.audio.rigid_work import add_option
    add_option(ap)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--drive-only", action="store_true",
                      help="Record A05 endpoints without audio")
    mode.add_argument("--record-drive", action="store_true",
                      help="Also record A05 endpoints during strict audio")
    ap.add_argument(
        "--strict-audio", metavar="MODULE:FACTORY",
        help="Require measured audio from a local calibration factory",
    )
    ap.add_argument(
        "--verify-strict-audio", action="store_true",
        help="Replay pressure and features in memory before acceptance",
    )
    ap.add_argument(
        "--no-save-strict-audio", action="store_true",
        help="Omit the strict NPZ without changing validation or HDF5",
    )
    from sensetwin.envs.sim2real_bench.strict_recording import OUTPUTS

    ap.add_argument("--strict-outputs", choices=sorted(OUTPUTS), nargs="*",
                    help="Select NPZ outputs and HDF5 feature inclusion")
    ap.add_argument("--microphone-model")
    ap.add_argument("--microphone-overrides", type=json.loads)
    ap.add_argument("--microphone-seed", type=int)
    ap.add_argument(
        "--verify-a04-preview", action="store_true",
        help="Archive and independently replay a rendered A04 preview",
    )


def _check_preview(ap, args):
    from .aud04_assets import TASK_ID

    invalid = (args.headless, args.collect, args.episodes > 0,
               args.task_id != TASK_ID, args.strict_audio is not None)
    if any(invalid):
        ap.error("--verify-a04-preview requires a rendered A04 preview")


def _checked(ap, args):
    if args.drive_only and any((args.strict_audio, args.verify_a04_preview)):
        ap.error("--drive-only excludes online audio options")
    return _strict_options(ap, args)


def _strict_options(ap, args):
    settings = (args.strict_outputs, args.microphone_model,
                args.microphone_overrides, args.microphone_seed)
    requested = any((args.record_drive, args.verify_strict_audio,
                     args.no_save_strict_audio,
                     any(value is not None for value in settings)))
    if requested and args.strict_audio is None:
        ap.error("strict audio options require --strict-audio")
    return args


def value_or_default(value, default):
    return default if value is None else value


def variants(text):
    if not text:
        return None
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def collect(task, args):
    n_eps = args.episodes if args.episodes > 0 else 10
    summary = collect_benchmark_dataset(
        task,
        num_episodes=n_eps,
        base_seed=value_or_default(args.seed, 1000),
        headless=args.headless,
        out_dir=args.out_dir,
        max_attempts_per_ep=args.max_attempts,
        variant_ids=variants(args.variants),
        tactile_type=args.tactile_type,
        camera_width=value_or_default(args.width, 320),
        camera_height=value_or_default(args.height, 240),
    )
    count_key = "passed_episodes" if args.headless else "saved_episodes"
    return summary[count_key] >= n_eps


def resolve(args):
    tasks = all_tasks()
    if args.task_id not in tasks:
        print(f"Unknown task_id: {args.task_id}. Available: {sorted(tasks)}")
        sys.exit(2)
    task = copy(tasks[args.task_id])
    task.rigid_work = args.rigid_work
    if args.verify_a04_preview:
        task.verify_a04_preview = True
        return task
    return _audio_task(task, args)


def _audio_task(task, args):
    from sensetwin.envs.sim2real_bench.strict_audio import selected
    from sensetwin.envs.sim2real_bench.strict_recording import OUTPUTS

    if args.drive_only:
        from sensetwin.envs.sim2real_bench.aud05_capture import configure
        return configure(task, only=True)
    return selected(
        task, args.strict_audio, record_drive=args.record_drive,
        verify=args.verify_strict_audio,
        persist=not args.no_save_strict_audio,
        outputs=value_or_default(args.strict_outputs, OUTPUTS),
        microphone_model=value_or_default(
            args.microphone_model, "empirical_reference",
        ),
        microphone_overrides=args.microphone_overrides,
        microphone_seed=value_or_default(args.microphone_seed, 0),
    )


def main():
    args = options()
    task = resolve(args)
    if args.collect or args.episodes > 0:
        sys.exit(int(not collect(task, args)))
    sys.exit(int(not preview(task, args)))


def preview(task, args):
    rep = run_benchmark_task(
        task,
        out_dir=args.out_dir,
        headless=args.headless,
        variant_id=args.variant,
        seed=args.seed,
        tactile_type=args.tactile_type,
        width=640 if args.width is None else args.width,
        height=480 if args.height is None else args.height,
        spp=args.spp,
        samples_per_iteration=args.samples_per_iteration,
        render_mode=args.render_mode,
        denoise=args.denoise,
        max_steps=args.max_steps,
    )
    return rep["success"]


if __name__ == "__main__":
    main()
