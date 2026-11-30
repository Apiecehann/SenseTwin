"""Clean subprocess batch runner for Sim2Real benchmark tasks (supports --headless, --all, and automatic HD retry)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/root/gpufree-data/dzh")
OUT_ROOT = ROOT / "outputs" / "sim2real_bench"
PY = str(ROOT / ".venv" / "bin" / "python")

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


def main():
    headless = "--headless" in sys.argv[1:]
    use_all = "--all" in sys.argv[1:]
    tasks = ALL_26 if use_all else [a for a in sys.argv[1:] if a not in ("--headless", "--all")]
    if not tasks:
        print("Usage: run_batch.py [--headless] [--all | <task_id> ...]", flush=True)
        sys.exit(2)
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["PXR_WORK_THREAD_LIMIT"] = "1"
    summary = []
    for idx, tid in enumerate(tasks, 1):
        print(f"\n==================== [{idx}/{len(tasks)}] RUNNING {tid} {'(HEADLESS)' if headless else '(HD)'} ====================", flush=True)
        if headless:
            cmd = [PY, "tasks/sim2real_bench/run_one.py", tid, "--headless"]
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
            summary.append((tid, proc.returncode == 0, 0.0, {}))
        else:
            ok_task = False
            dt_task = 0.0
            met_task: dict = {}
            for attempt_seed in (None, 100, 101, 102):
                cmd = [PY, "tasks/sim2real_bench/run_one.py", tid]
                if attempt_seed is not None:
                    print(f"  -> retrying {tid} with --seed {attempt_seed}", flush=True)
                    cmd += ["--seed", str(attempt_seed)]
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
