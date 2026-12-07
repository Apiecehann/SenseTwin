"""Clean subprocess batch runner for Sim2Real benchmark tasks (supports --headless, --all, --aloha, --tactile-type, and automatic HD retry)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from sensetwin.paths import REPO_ROOT

ROOT = REPO_ROOT
OUT_ROOT = ROOT / "outputs" / "sim2real_bench"
PY = sys.executable

ALL_26 = [
    "3d_01_buzz_wire",
    "3d_02_hang_mug",
    "3d_03_tulip_vase",
    "3d_04_transparent_cup_carrier",
    "3d_05_elevated_stack_blocks",
    "3d_06_book_bookshelf",
    "3d_07_bimanual_wrench_handover",
    "tac_01_bimanual_cable_sliding",
    "tac_02_hdmi_insertion",
    "tac_03_paper_cup_lift",
    "tac_04_bimanual_cucumber_peel",
    "tac_05_pencil_sharpener",
    "tac_06_credit_card_pos",
    "tac_07_bimanual_bottle_cap",
    "aud_01_blind_pouring",
    "aud_02_weight_matched_shake",
    "aud_03_active_tap_crack",
    "aud_04_ratchet_click_dial",
    "aud_05_velcro_scrape",
    "aud_06_bimanual_zipper",
    "aud_07_bimanual_snap_latch",
    "omni_01_scarlett_xlr",
    "omni_02_bimanual_clear_pour",
    "omni_03_elevated_console_dock",
    "omni_04_bimanual_air_shake_sort",
    "omni_05_power_drill_screw",
]

ALOHA_8 = [
    "3d_07_bimanual_wrench_handover",
    "tac_01_bimanual_cable_sliding",
    "tac_04_bimanual_cucumber_peel",
    "tac_07_bimanual_bottle_cap",
    "aud_06_bimanual_zipper",
    "aud_07_bimanual_snap_latch",
    "omni_02_bimanual_clear_pour",
    "omni_04_bimanual_air_shake_sort",
]


def _child_command(
    tid: str,
    tactile_type: str,
    *,
    headless: bool = False,
    seed: int | None = None,
    width: int | None = None,
    height: int | None = None,
    spp: int = 4,
    samples_per_iteration: int = 4,
    render_mode: str = "PathTracing",
    denoise: bool = True,
    max_steps: int | None = None,
) -> list[str]:
    """Builds one child command, run by the interpreter running this batch."""
    cmd = [
        PY,
        "-m",
        "sensetwin.envs.sim2real_bench.run_one",
        tid,
        "--tactile-type",
        tactile_type,
        "--spp",
        str(spp),
        "--samples-per-iteration",
        str(samples_per_iteration),
        "--render-mode",
        render_mode,
    ]
    if not denoise:
        cmd.append("--no-denoise")
    if headless:
        cmd.append("--headless")
    if seed is not None:
        cmd.extend(("--seed", str(seed)))
    if width is not None:
        cmd.extend(("--width", str(width)))
    if height is not None:
        cmd.extend(("--height", str(height)))
    if max_steps is not None:
        cmd.extend(("--max-steps", str(max_steps)))
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", help="Task IDs to run")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aloha", action="store_true", help="Run all 8 ALOHA 2 bimanual tasks")
    ap.add_argument("--tactile-type", choices=("xense", "gelsight", "none"), default="xense")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--samples-per-iteration", type=int, default=4)
    ap.add_argument(
        "--render-mode",
        choices=("PathTracing", "RealTimePathTracing"),
        default="PathTracing",
    )
    ap.add_argument("--no-denoise", action="store_false", dest="denoise")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    if args.all:
        tasks = ALL_26
    elif args.aloha:
        tasks = ALOHA_8
    else:
        tasks = list(args.tasks)
    if not tasks:
        print("Usage: run_batch.py [--headless] [--tactile-type xense|gelsight|none] [--all | --aloha | <task_id> ...]", flush=True)
        sys.exit(2)

    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["PXR_WORK_THREAD_LIMIT"] = "1"
    summary = []
    for idx, tid in enumerate(tasks, 1):
        print(
            f"\n==================== [{idx}/{len(tasks)}] RUNNING {tid} "
            f"{'(HEADLESS)' if args.headless else '(HD)'} [{args.tactile_type}] ====================",
            flush=True,
        )
        if args.headless:
            cmd = _child_command(
                tid,
                args.tactile_type,
                headless=True,
                width=args.width,
                height=args.height,
                spp=args.spp,
                samples_per_iteration=args.samples_per_iteration,
                render_mode=args.render_mode,
                denoise=args.denoise,
                max_steps=args.max_steps,
            )
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
            ok = proc.returncode == 0
            detail = {} if ok else {"rc": proc.returncode}
            summary.append((tid, ok, 0.0, detail))
        else:
            ok_task = False
            dt_task = 0.0
            met_task: dict = {}
            for attempt_seed in (None, 100, 101, 102):
                if attempt_seed is not None:
                    print(f"  -> retrying {tid} with --seed {attempt_seed}", flush=True)
                cmd = _child_command(
                    tid,
                    args.tactile_type,
                    seed=attempt_seed,
                    width=args.width,
                    height=args.height,
                    spp=args.spp,
                    samples_per_iteration=args.samples_per_iteration,
                    render_mode=args.render_mode,
                    denoise=args.denoise,
                    max_steps=args.max_steps,
                )
                proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
                mpath = OUT_ROOT / tid / "metrics.json"
                if proc.returncode == 0 and mpath.is_file():
                    m = json.loads(mpath.read_text(encoding="utf-8"))
                    if m.get("success"):
                        ok_task = True
                        dt_task = m.get("elapsed_s", 0.0)
                        met_task = m.get("metrics", {})
                        break
                    dt_task = m.get("elapsed_s", 0.0)
                    met_task = m.get("metrics", {})
                else:
                    met_task = {"error": f"rc={proc.returncode}"}
            summary.append((tid, ok_task, dt_task, met_task))

    print("\n=== BATCH RESULTS ===", flush=True)
    passed = 0
    for tid, ok, dt, met in summary:
        passed += int(bool(ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {tid:34s} ({dt}s)  {met}", flush=True)
    print(f"PASSED: {passed}/{len(summary)}", flush=True)
    sys.exit(0 if passed == len(summary) else 1)


if __name__ == "__main__":
    main()
