"""Direct headless/render verifier for any Sim-26 BenchTaskDef (`module:factory`)."""
from __future__ import annotations

import argparse
import importlib
import json
import tempfile
from pathlib import Path

from sensetwin.envs.sim2real_bench.harness import run_benchmark_task


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", help="e.g. sensetwin.envs.sim2real_bench.tac_05_card_swipe:task_tac_05_card_swipe")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variant", type=int, default=0)
    ap.add_argument("--tactile-type", default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    mod_name, fn_name = args.spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    task = getattr(mod, fn_name)()
    tt = args.tactile_type or ("gelsight" if task.robot_mode == "aloha_bimanual" else "xense")
    out_dir = args.out_dir or Path(tempfile.gettempdir()) / "sim26_verify" / task.task_id
    rep = run_benchmark_task(
        task,
        out_dir=out_dir,
        headless=args.headless,
        variant_id=args.variant,
        seed=args.seed,
        tactile_type=tt,
    )
    print(f"RESULT {task.task_id}: success={rep['success']} metrics={json.dumps(rep.get('metrics', {}), default=str)}")
    return 0 if rep["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
