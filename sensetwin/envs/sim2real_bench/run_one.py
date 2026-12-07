"""Run one Sim2Real benchmark task: single HD preview, headless multi-episode stress test, or OSL HDF5 dataset collection."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sensetwin.envs.sim2real_bench.collector import collect_benchmark_dataset
from sensetwin.envs.sim2real_bench.harness import run_benchmark_task
from sensetwin.envs.sim2real_bench.tasks_3d import get_tasks as get_3d
from sensetwin.envs.sim2real_bench.tasks_audio import get_tasks as get_audio
from sensetwin.envs.sim2real_bench.tasks_omni import get_tasks as get_omni
from sensetwin.envs.sim2real_bench.tasks_tactile import get_tasks as get_tactile


def all_tasks():
    return {t.task_id: t for t in (get_3d() + get_tactile() + get_audio() + get_omni())}


def main():
    ap = argparse.ArgumentParser(description="Run or collect a Sim2Real benchmark task.")
    ap.add_argument("task_id", help="Task identifier (e.g. tac_01_bimanual_cable_sliding)")
    ap.add_argument("--headless", action="store_true", help="Disable OVRTX rendering for fast 240 Hz physics verification")
    ap.add_argument("--collect", action="store_true", help="Collect multi-episode randomized OSL HDF5 dataset")
    ap.add_argument("--episodes", type=int, default=0, help="Number of randomized episodes to run (enables collector)")
    ap.add_argument("--variant", type=int, default=0, help="Geometry variant index for single preview run")
    ap.add_argument("--variants", type=str, default=None, help="Comma-separated variant IDs for multi-episode collection (e.g. 0,1)")
    ap.add_argument("--seed", type=int, default=None, help="Random seed (base seed in multi-episode mode)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional custom output directory")
    ap.add_argument("--max-attempts", type=int, default=3, help="Max attempts per episode in collection mode")
    ap.add_argument(
        "--tactile-type",
        choices=("xense", "gelsight", "none"),
        default="xense",
        help="Optical tactile sensor hardware & GPU-Taxim model (`xense` default, `gelsight` GelSight Mini, or `none` for stock bare gripper)",
    )
    args = ap.parse_args()

    tasks = all_tasks()
    if args.task_id not in tasks:
        print(f"Unknown task_id: {args.task_id}. Available: {sorted(tasks.keys())}")
        sys.exit(2)
    task = tasks[args.task_id]

    if args.collect or args.episodes > 0:
        n_eps = args.episodes if args.episodes > 0 else 10
        v_list = [int(x.strip()) for x in args.variants.split(",") if x.strip()] if args.variants else None
        summary = collect_benchmark_dataset(
            task,
            num_episodes=n_eps,
            base_seed=1000 if args.seed is None else args.seed,
            headless=args.headless,
            out_dir=args.out_dir,
            max_attempts_per_ep=args.max_attempts,
            variant_ids=v_list,
            tactile_type=args.tactile_type,
        )
        sys.exit(0 if summary["saved_episodes"] >= n_eps else 1)

    rep = run_benchmark_task(
        task,
        out_dir=args.out_dir,
        headless=args.headless,
        variant_id=args.variant,
        seed=args.seed,
        tactile_type=args.tactile_type,
    )
    sys.exit(0 if rep["success"] else 1)


if __name__ == "__main__":
    main()
