"""CLI entry point for SenseTwin-Bench (26 tasks across Geometric, Tactile, Acoustic, and Omni-Modal tracks)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

TRACK_PREFIXES = (
    ("Geometric", "3d_"),
    ("Tactile", "tac_"),
    ("Acoustic", "aud_"),
    ("Omni-Modal", "omni_"),
)


def _load_bench_tasks():
    from sensetwin.envs.sim2real_bench.tasks_3d import get_tasks as get_3d
    from sensetwin.envs.sim2real_bench.tasks_audio import get_tasks as get_audio
    from sensetwin.envs.sim2real_bench.tasks_omni import get_tasks as get_omni
    from sensetwin.envs.sim2real_bench.tasks_tactile import get_tasks as get_tactile

    return {t.task_id: t for t in (get_3d() + get_tactile() + get_audio() + get_omni())}


def _print_task_table() -> int:
    tasks = _load_bench_tasks()
    print(f"SenseTwin-Bench: {len(tasks)} tasks across 4 modality tracks\n")
    for track_name, prefix in TRACK_PREFIXES:
        matched = [t for tid, t in sorted(tasks.items()) if tid.startswith(prefix)]
        print(f"[{track_name} Track] ({len(matched)} tasks)")
        for t in matched:
            emb = getattr(t, "robot", None) or ("aloha2_bimanual" if "bimanual" in t.task_id else "franka_fr3")
            print(f"  - {t.task_id:<34s}  embodiment={emb}")
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/bench.py",
        description="List, preview, or collect demonstrations on SenseTwin-Bench (26 tasks across 4 tracks).",
    )
    ap.add_argument("--list", action="store_true", help="List all 26 SenseTwin-Bench tasks grouped by modality track")
    ap.add_argument("mode", nargs="?", choices=("run", "collect"), help="Execution mode (`run` single rollout or `collect` HDF5 dataset)")
    ap.add_argument("task_id", nargs="?", help="Task ID (e.g. `3d_01_buzz_wire`, `tac_04_bimanual_cucumber_peel`, `omni_01_scarlett_xlr`)")
    ap.add_argument("--tactile-type", choices=("xense", "gelsight"), default="xense", help="Visuo-tactile sensor (`xense` or `gelsight`)")
    ap.add_argument("--episodes", type=int, default=10, help="Number of episodes for `collect` mode")
    ap.add_argument("--variant", type=int, default=0, help="Variant index for `run` mode")
    ap.add_argument("--variants", type=str, default=None, help="Comma-separated variant IDs for `collect` mode")
    ap.add_argument("--seed", type=int, default=None, help="Random seed")
    ap.add_argument("--headless", action="store_true", help="Run fast headless physics without raytraced rendering")
    ap.add_argument("--max-attempts", type=int, default=3, help="Max attempts per episode in `collect` mode")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.list:
        return _print_task_table()
    if not args.mode or not args.task_id:
        ap.print_help()
        return 2

    tasks = _load_bench_tasks()
    if args.task_id not in tasks:
        print(f"Unknown task_id {args.task_id!r}. Run `--list` to inspect all {len(tasks)} tasks.", file=sys.stderr)
        return 2
    task = tasks[args.task_id]

    if args.mode == "collect":
        from sensetwin.envs.sim2real_bench.collector import collect_benchmark_dataset

        v_list = [int(x.strip()) for x in args.variants.split(",") if x.strip()] if args.variants else None
        summary = collect_benchmark_dataset(
            task,
            num_episodes=args.episodes,
            base_seed=1000 if args.seed is None else args.seed,
            headless=args.headless,
            out_dir=args.out_dir,
            max_attempts_per_ep=args.max_attempts,
            variant_ids=v_list,
            tactile_type=args.tactile_type,
        )
        return 0 if summary["saved_episodes"] >= args.episodes else 1

    from sensetwin.envs.sim2real_bench.harness import run_benchmark_task

    rep = run_benchmark_task(
        task,
        out_dir=args.out_dir,
        headless=args.headless,
        variant_id=args.variant,
        seed=args.seed,
        tactile_type=args.tactile_type,
    )
    return 0 if rep["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
