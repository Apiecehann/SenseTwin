#!/usr/bin/env python3
"""Universal Stage-3 Multi-View + 3-Seed Headless + 48 kHz WorldSonus Audio Runner for All 26 SenseTwin-Bench (Sim-26) Tasks."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import imageio.v3 as iio

REPO_ROOT = Path(__file__).resolve().parents[1]

TASK_SPECS = {
    # 3D Geometric Track (8: 5 Franka single-arm + 3 ALOHA 2 bimanual, non-tactile)
    "3d_01_stack_blocks_three": ("3D", "01_Stack_Blocks", "none"),
    "3d_02_hang_mug": ("3D", "02_Hang_Mug", "none"),
    "3d_03_roofed_bookshelf": ("3D", "03_Roofed_Bookshelf", "none"),
    "3d_04_cabinet_door_place": ("3D", "04_Cabinet_Door", "none"),
    "3d_05_tulip_vase": ("3D", "05_Flower_Vase", "none"),
    "3d_06_bimanual_pen_capping": ("3D", "06_Pen_Capping", "none"),
    "3d_07_bimanual_fold_glasses": ("3D", "07_Fold_Glasses", "none"),
    "3d_08_bimanual_hang_frame": ("3D", "08_Hang_Frame", "none"),
    # Tactile Track (8: 5 Franka single-arm + 3 ALOHA 2 bimanual, XenseWS)
    "tac_01_fragile_chip": ("Tactile", "01_Fragile_Chip", "xense"),
    "tac_02_automotive_connector": ("Tactile", "02_PDU_Connector", "xense"),
    "tac_03_tilt_whiteboard_wipe": ("Tactile", "03_Whiteboard_Wipe", "xense"),
    "tac_04_lightbulb_screw": ("Tactile", "04_Lightbulb_Screw", "xense"),
    "tac_05_card_swipe": ("Tactile", "05_Card_Swipe", "xense"),
    "tac_06_bimanual_zipper": ("Tactile", "06_Pouch_Zipper", "xense"),
    "tac_07_bimanual_damped_box": ("Tactile", "07_Damped_Box", "xense"),
    "tac_08_bimanual_bottle_cap": ("Tactile", "08_Bottle_Cap", "xense"),
    # Acoustic Track (5: 4 Franka single-arm + 1 ALOHA 2 bimanual, 48 kHz WorldSonus)
    "aud_01_blind_pouring": ("Audio", "01_Blind_Pouring", "none"),
    "aud_02_pill_counting": ("Audio", "02_Pill_Counting", "none"),
    "aud_03_shake_classify_canister": ("Audio", "03_Shake_Canister", "none"),
    "aud_04_spatula_scrape": ("Audio", "04_Spatula_Scrape", "none"),
    "aud_05_bimanual_ukulele_tuning": ("Audio", "05_Ukulele_Tuning", "none"),
    # Omni-Modal Track (5: 3 Franka single-arm + 2 ALOHA 2 bimanual, XenseWS + 48 kHz WorldSonus)
    "omni_01_power_drill_screw": ("Omni", "01_Power_Drill_Screw", "xense"),
    "omni_02_board_slot_insertion": ("Omni", "02_Board_Slot_Insertion", "xense"),
    "omni_03_snap_lock_lunchbox": ("Omni", "03_Snap_Lock_Lunchbox", "xense"),
    "omni_04_bimanual_stapler": ("Omni", "04_Bimanual_Stapler", "xense"),
    "omni_05_bimanual_slot_battery": ("Omni", "05_Bimanual_Slot_Battery", "xense"),
}

OUT_BASE = Path(os.environ.get("SENSETWIN_STAGE3_OUT", str(REPO_ROOT / "outputs" / "stage3_batch")))


def run_cmd(cmd: list[str], log_path: Path, env: dict[str, str], retries: int = 5) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rc = 1
    for attempt in range(retries + 1):
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, env=env)
        rc = proc.returncode
        if rc not in (134, 139, -11, -6):
            break
        print(f"  [retry {attempt+1}/{retries}] transient crash rc={rc}, retrying in 2s...", flush=True)
        time.sleep(2.0)
    return rc


def pick_five_frames(rep: dict, n_frames: int) -> list[tuple[str, int]]:
    pf = rep.get("metrics", {}).get("phase_frames", {})
    if isinstance(pf, dict) and len(pf) >= 4:
        items = sorted([(k, int(v)) for k, v in pf.items() if isinstance(v, (int, float))], key=lambda x: x[1])
        active_span = min(n_frames - 1, max(int(items[-1][1]) + 18, int(0.45 * n_frames)))
        targets = [int(0.36 * active_span), int(0.68 * active_span), int(0.88 * active_span)]
        chosen = []
        used_idx = {0, max(0, n_frames - 4)}
        for idx_num, tgt in enumerate(targets, start=2):
            best_k, best_f = min(items, key=lambda kv: abs((kv[1] + 6) - tgt))
            f_pick = max(1, min(n_frames - 6, best_f + 6))
            while f_pick in used_idx and f_pick < n_frames - 6:
                f_pick += 1
            used_idx.add(f_pick)
            clean_k = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in best_k)[:18].strip("_")
            chosen.append((f"{idx_num:02d}_{clean_k}", f_pick))
        return [("01_start", 0)] + chosen + [("05_final", max(0, n_frames - 4))]
    return [
        ("01_start", 0),
        ("02_approach", int(0.24 * (n_frames - 1))),
        ("03_action", int(0.52 * (n_frames - 1))),
        ("04_complete", int(0.78 * (n_frames - 1))),
        ("05_final", max(0, n_frames - 4)),
    ]


def episode_gate(report: dict, task_id: str, rc: int) -> tuple[bool, int | None, int | None]:
    metrics = report.get("metrics", {})
    ready = metrics.get("ready_robot_prop_contacts")
    inter_arm = metrics.get("kinematics", {}).get("inter_arm_contact_steps")
    bimanual = "bimanual" in task_id
    expected_robot = "aloha_bimanual" if bimanual else "franka_robotiq"
    ok = (
        rc == 0
        and report.get("task_id") == task_id
        and report.get("robot_mode") == expected_robot
        and report.get("success") is True
        and type(ready) is int and ready == 0
        and (not bimanual or (type(inter_arm) is int and inter_arm == 0))
    )
    return ok, ready, inter_arm


def process_task(task_id: str, headless_only: bool = False, probe_seed: int | None = None) -> dict:
    if probe_seed is not None and not headless_only:
        raise ValueError("A single-seed probe requires --headless-only")
    suite, folder, tac_flag = TASK_SPECS[task_id]
    t0 = time.time()
    tdir = OUT_BASE / "work" / task_id
    ddir = OUT_BASE / "delivery" / suite / folder

    env = os.environ.copy()
    env["VIRTUAL_ENV"] = str(REPO_ROOT / ".venv")
    env["PATH"] = f"{REPO_ROOT / '.venv' / 'bin'}:{env.get('PATH', '')}"
    env["SENSETWIN_CAMERA_PROFILE"] = "lab_real2sim"
    env["PXR_WORK_THREAD_LIMIT"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"

    launcher = os.environ.get("ISAACLAB_WRAPPER") or shutil.which("isaaclab_locked.sh", path=env["PATH"])
    python_cmd = [launcher, "-p"] if launcher else [sys.executable]
    headless_results = {}
    for s in ((0, 1, 2) if probe_seed is None else (probe_seed,)):
        stage = f"headless_{s}" if probe_seed is None else f"probe_{s}"
        hdir = tdir / stage
        if hdir.exists():
            shutil.rmtree(hdir)
        cmd = [
            *python_cmd, "-m",
            "sensetwin.envs.sim2real_bench.run_one",
            task_id, "--headless", "--seed", str(s),
            "--tactile-type", tac_flag,
            "--out-dir", str(hdir),
        ]
        rc = run_cmd(cmd, tdir / f"{stage}.log", env)
        mfile = hdir / "metrics.json"
        if not mfile.is_file():
            print(f"[{task_id}] ERROR: headless seed {s} did not write metrics.json (rc={rc})", flush=True)
            return {"task_id": task_id, "ok": False, "stage": stage, "rc": rc}
        hm = json.loads(mfile.read_text(encoding="utf-8"))
        m_sub = hm.get("metrics", {})
        passed, rc_prop, ia_steps = episode_gate(hm, task_id, rc)
        headless_results[str(s)] = {
            "seed": s,
            "success": bool(hm.get("success", False)),
            "metrics": m_sub,
        }
        print(
            f"[{task_id}] headless seed {s}: success={hm.get('success')} ready_contacts={rc_prop} inter_arm={ia_steps} rc={rc}",
            flush=True,
        )
        if not passed:
            return {"task_id": task_id, "ok": False, "stage": stage, "rc": rc, "metrics": m_sub}

    if headless_only:
        if probe_seed is not None:
            return {"task_id": task_id, "ok": True, "stage": stage, "metrics": m_sub}
        max_rc = max(v["metrics"]["ready_robot_prop_contacts"] for v in headless_results.values())
        max_ia = None
        if "bimanual" in task_id:
            max_ia = max(v["metrics"]["kinematics"]["inter_arm_contact_steps"] for v in headless_results.values())
        return {
            "task_id": task_id,
            "ok": True,
            "stage": "headless_3seeds_pass",
            "max_ready_contacts": max_rc,
            "max_inter_arm_contacts": max_ia,
            "elapsed_s": round(time.time() - t0, 1),
        }

    if ddir.exists():
        shutil.rmtree(ddir)
    ddir.mkdir(parents=True, exist_ok=True)

    rdir = tdir / "render_0"
    if rdir.exists():
        shutil.rmtree(rdir)
    cmd_r = [
        *python_cmd, "-m",
        "sensetwin.envs.sim2real_bench.run_one",
        task_id, "--seed", "0", "--width", "640", "--height", "640",
        "--tactile-type", tac_flag,
        "--out-dir", str(rdir),
    ]
    rc_r = run_cmd(cmd_r, tdir / "render_0.log", env)
    mfile_r = rdir / "metrics.json"
    if not mfile_r.is_file():
        print(f"[{task_id}] ERROR: render_0 did not write metrics.json (rc={rc_r})", flush=True)
        return {"task_id": task_id, "ok": False, "stage": "render_0", "rc": rc_r}
    rep = json.loads(mfile_r.read_text(encoding="utf-8"))
    print(f"[{task_id}] render seed 0: success={rep.get('success')} rc={rc_r} elapsed={time.time()-t0:.1f}s", flush=True)
    passed, ready_contacts, inter_arm_contacts = episode_gate(rep, task_id, rc_r)
    if not passed:
        return {"task_id": task_id, "ok": False, "stage": "render_0", "rc": rc_r, "metrics": rep.get("metrics", {})}

    is_bimanual = (rep.get("robot_mode") == "aloha_bimanual")
    views = (
        ["third_view_640x640.mp4", "wrist_left_640x640.mp4", "wrist_right_640x640.mp4", "multiview_preview.mp4"]
        if is_bimanual
        else ["third_view_640x640.mp4", "wrist_640x640.mp4", "multiview_preview.mp4"]
    )
    for v in views:
        shutil.copy2(rdir / v, ddir / v)

    # Audio WorldSonus 48 kHz stereo dubbing for BOTH 'audio' AND 'omni' modalities!
    if rep.get("modality") in ("audio", "omni"):
        env_dub = env.copy()
        ws_dir = os.environ.get("WORLDSONUS_ROOT", str(REPO_ROOT.parent / "audio-research" / "worldsonus-physics"))
        ws_py = f"{ws_dir}/.venv/bin/python"
        env_dub["WORLDSONUS_ROOT"] = ws_dir
        env_dub["PHYSICAL_MAPPER_ROOT"] = os.environ.get("PHYSICAL_MAPPER_ROOT", str(REPO_ROOT.parent / "audio-research" / "physical-mapper"))
        env_dub["PYTHONPATH"] = f"{REPO_ROOT}:{ws_dir}:" + env_dub.get("PYTHONPATH", "")
        env_dub["HF_HUB_OFFLINE"] = "1"
        dub_cmd = [
            ws_py, "-m",
            "sensetwin.envs.sim2real_bench.dub_worldsonus",
            "--root", str(tdir), "--tasks", "render_0",
        ]
        rc_d = run_cmd(dub_cmd, tdir / "dub_worldsonus.log", env_dub, retries=1)
        print(f"[{task_id}] dub_worldsonus rc={rc_d}", flush=True)
        if rc_d != 0:
            return {"task_id": task_id, "ok": False, "stage": "dub_worldsonus", "rc": rc_d}
        wav_p = rdir / "rendered.wav"
        vwa_p = rdir / "video_dubbed.mp4"
        if wav_p.is_file():
            shutil.copy2(wav_p, ddir / "audio.wav")
        if vwa_p.is_file():
            shutil.copy2(vwa_p, ddir / "video_with_audio.mp4")
        if (rdir / "audio_report.json").is_file():
            rep["audio_dub_report"] = json.loads((rdir / "audio_report.json").read_text(encoding="utf-8"))
        if wav_p.is_file():
            mv_aud = ddir / "multiview_with_audio.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(ddir / "multiview_preview.mp4"),
                "-i", str(wav_p),
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest",
                str(mv_aud),
            ], stdin=subprocess.DEVNULL, check=True)
            views = views + ["video_with_audio.mp4", "multiview_with_audio.mp4"]

    rep["render_seed"] = 0
    rep["camera_profile"] = "aloha2_calibrated" if is_bimanual else "lab_real2sim"
    rep["views"] = views
    min_tcp_z = float(rep.get("metrics", {}).get("kinematics", {}).get("min_tcp_z_m", 0.0))
    if not is_bimanual and tac_flag == "none":
        rep["metrics"]["min_fingertip_table_clearance_mm"] = round((min_tcp_z - 0.0175) * 1000.0, 2)
    rep["headless_seeds"] = headless_results

    mv_frames = iio.imread(rdir / "multiview_preview.mp4")
    tv_frames = iio.imread(rdir / "third_view_640x640.mp4")
    picks = pick_five_frames(rep, len(mv_frames))

    if is_bimanual:
        wl_frames = iio.imread(rdir / "wrist_left_640x640.mp4")
        wr_frames = iio.imread(rdir / "wrist_right_640x640.mp4")
        for tag, idx in picks:
            idx = max(0, min(len(mv_frames) - 1, idx))
            iio.imwrite(ddir / f"frame_{tag}.png", mv_frames[idx])
            iio.imwrite(ddir / f"third_{tag}.png", tv_frames[idx])
            iio.imwrite(ddir / f"wrist_left_{tag}.png", wl_frames[idx])
            iio.imwrite(ddir / f"wrist_right_{tag}.png", wr_frames[idx])
    else:
        wv_frames = iio.imread(rdir / "wrist_640x640.mp4")
        for tag, idx in picks:
            idx = max(0, min(len(mv_frames) - 1, idx))
            iio.imwrite(ddir / f"frame_{tag}.png", mv_frames[idx])
            iio.imwrite(ddir / f"third_{tag}.png", tv_frames[idx])
            iio.imwrite(ddir / f"wrist_{tag}.png", wv_frames[idx])

    (ddir / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "task_id": task_id,
        "ok": True,
        "suite": suite,
        "folder": folder,
        "min_tcp_z_m": round(min_tcp_z, 4),
        "ready_contacts": ready_contacts,
        "inter_arm_contacts": inter_arm_contacts,
        "min_inter_arm_mm": rep["metrics"].get("kinematics", {}).get("min_inter_arm_clearance_mm"),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--headless-only", action="store_true")
    parser.add_argument("--probe-seed", type=int, help="Run one diagnostic episode in a separate work directory")
    args = parser.parse_args()
    if args.probe_seed is not None and not args.headless_only:
        parser.error("--probe-seed requires --headless-only")
    task_ids = args.tasks or list(TASK_SPECS)
    if set(task_ids) - TASK_SPECS.keys():
        parser.error("Unknown task identifier")
    summaries = []
    all_ok = True
    for tid in task_ids:
        res = process_task(tid, headless_only=args.headless_only, probe_seed=args.probe_seed)
        summaries.append(res)
        print("SUMMARY_ITEM:", json.dumps(res, ensure_ascii=False), flush=True)
        if not res.get("ok"):
            all_ok = False
    print("BATCH_SUMMARY:", json.dumps(summaries, indent=2, ensure_ascii=False), flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
