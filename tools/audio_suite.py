"""Enumerate or run the 32 robot Audio tasks (tasks §17.8)."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
from tasks.audio_physical.catalog import TASKS


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--list",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="list task selectors and controllers without simulation",
    )
    parser.add_argument(
        "--status",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="report latest completed results without simulation",
    )
    parser.add_argument(
        "--task",
        nargs="+",
        default=[],
        help="catalogue names, or all; no selection only lists",
    )
    parser.add_argument("--seed", type=int, default=1043, help="initial episode seed")
    parser.add_argument("--episodes", type=int, default=1, help="episodes per task")
    parser.add_argument("--device", default="cuda:0", help="simulation device")
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs") / "audio",
        help="recording and suite manifest root",
    )
    parser.add_argument(
        "--camera",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="render during collection",
    )
    args = parser.parse_args(argv)
    unknown = set(args.task) - set(TASKS) - {"all"}
    if unknown:
        parser.error(f"unknown task names: {sorted(unknown)}")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    return args


def main(argv=None):
    args = arguments(argv)
    if args.status:
        from tools.audio_suite_result import latest_status

        chosen = args.task if args.task and "all" not in args.task else TASKS
        for name in chosen:
            status, passed, total = latest_status(
                args.run_root / name.replace("_", "-")
            )
            print(f"{name:16s} {status:18s} {passed}/{total}")
        return 0
    if args.list or not args.task:
        for task in TASKS.values():
            print(
                f"{task.number:02d} {task.name:16s} {task.task_id:36s} {task.controller:18s} {' '.join(task.selector_args)}"
            )
        return 0
    chosen = list(TASKS) if "all" in args.task else list(dict.fromkeys(args.task))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    output = args.run_root / "suite" / stamp
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"seed": args.seed, "episodes": args.episodes, "tasks": []}
    for name in chosen:
        task = TASKS[name]
        root = args.run_root / name.replace("_", "-")
        command = [
            sys.executable,
            "tools/run_task.py",
            *task.selector_args,
            "--mode",
            "eval",
            "--controller",
            task.controller,
            "--episodes",
            str(args.episodes),
            "--max-steps",
            str(task.max_steps * args.episodes),
            "--seed",
            str(args.seed),
            "--num-envs",
            "1",
            "--device",
            args.device,
            "--physics-preset",
            "precise",
            "--cuda-graph",
            "--run-root",
            str(root),
            "--camera" if args.camera else "--no-camera",
            "--video-env",
            "0",
            "--view",
            "none",
            "--deps",
            "check",
            "--no-deps-strict",
            "--no-deps-upgrade",
            "--no-deps-report",
        ]
        started = time.time()
        with (output / f"{name}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        summaries = sorted(
            (p for p in root.glob("*/*/summary.json") if p.stat().st_mtime >= started),
            key=lambda p: p.stat().st_mtime,
        )
        result = {
            "name": name,
            "task_id": task.task_id,
            "returncode": process.returncode,
            "status": "command_error" if process.returncode else "missing_summary",
        }
        if summaries:
            summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
            result["summary"] = str(summaries[-1])
            result["evaluation"] = summary
            # tools/run_task uses a completed run summary as its evidence.
            from tools.audio_suite_result import completed_successes

            passed, total = completed_successes(summary)
            result["successes"], result["episodes"] = passed, total
            if process.returncode == 0:
                result["status"] = (
                    "passed"
                    if total >= args.episodes and passed == total
                    else "physical_failure"
                )
        manifest["tasks"].append(result)
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        print(f'{name}: {result["status"]}', flush=True)
    print(f'Manifest: {output / "manifest.json"}')
    return int(any(r["status"] != "passed" for r in manifest["tasks"]))


if __name__ == "__main__":
    raise SystemExit(main())
