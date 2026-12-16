"""Unified CLI for SenseTwin-Bench (Sim-26: 26 manipulation tasks) and SenseTwin-SonicBench (91 physical-acoustic scenes)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sensetwin.envs.sim2real_bench.catalog import COLLECTION_SPLITS, TRACKS

TRACK_PREFIXES = tuple((label, prefix + "_") for prefix, _, label in TRACKS.values())


def _load_manip_tasks():
    from sensetwin.envs.sim2real_bench import all_tasks

    return all_tasks()


def _print_manip_table() -> int:
    tasks = _load_manip_tasks()
    print(f"SenseTwin-Bench (Sim-26): {len(tasks)} manipulation tasks across 4 modality tracks\n")
    for track_name, prefix in TRACK_PREFIXES:
        matched = [t for tid, t in sorted(tasks.items()) if tid.startswith(prefix)]
        print(f"[{track_name} Track] ({len(matched)} tasks)")
        for t in matched:
            emb = "aloha2_bimanual" if getattr(t, "robot_mode", "") == "aloha_bimanual" else "franka_fr3"
            print(f"  - {t.task_id:<36s}  embodiment={emb}")
        print()
    return 0


def _print_sonic_table() -> int:
    from sensetwin.envs.sonic_bench import sonic_scenes_by_family

    grouped = sonic_scenes_by_family()
    total = sum(len(v) for v in grouped.values())
    total_vars = sum(len(sc.variants) for scs in grouped.values() for sc in scs)
    print(f"SenseTwin-SonicBench: {total} physical-acoustic scenes ({total_vars} controlled variants) across P1-P7\n")
    for fam, scenes in grouped.items():
        if not scenes:
            continue
        fam_vars = sum(len(sc.variants) for sc in scenes)
        print(f"[{fam} · {scenes[0].family_title}] ({len(scenes)} scenes, {fam_vars} variants)")
        for sc in scenes:
            v_str = "/".join(sc.variants.keys())
            sim_tag = f"  sim_env={sc.sim_env_id}" if sc.sim_env_id else ""
            print(f"  - {sc.scene_id:<26s}  [{v_str:<7s}]  {sc.title_en:<34s}{sim_tag}")
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/bench.py",
        description="Run or inspect SenseTwin-Bench (`--suite manip`, Sim-26) and SenseTwin-SonicBench (`--suite sonic`, 91 scenes).",
    )
    ap.add_argument(
        "--suite",
        choices=("manip", "sonic"),
        default="manip",
        help="Benchmark suite: `manip` (SenseTwin-Bench Sim-26) or `sonic` (SenseTwin-SonicBench, 91 P1-P7 scenes)",
    )
    ap.add_argument("--list", action="store_true", help="List all tasks/scenes in the selected benchmark suite")
    ap.add_argument(
        "mode",
        nargs="?",
        choices=("run", "collect", "synth", "eval"),
        help="`run` / `collect` for `manip`; `synth` / `eval` for `sonic`",
    )
    ap.add_argument("task_id", nargs="?", help="Task or scene ID (e.g. `3d_01_stack_blocks_three`, `omni_01_power_drill_screw`, `P1/01_tap`)")
    ap.add_argument("--tactile-type", choices=("xense", "gelsight", "none"), default=None, help="Visuo-tactile sensor (`xense` for Franka, `gelsight` for ALOHA 2, or `none` for stock bare gripper pads)")
    ap.add_argument("--collection-v2", choices=COLLECTION_SPLITS,
                    help="Opt-in stratified scripted collection, post-action QA and split-specific seeds")
    ap.add_argument("--episodes", type=int, default=10, help="Number of episodes for `collect` mode")
    ap.add_argument("--variant", type=int, default=0, help="Variant index for `manip` `run` mode")
    ap.add_argument("--variants", type=str, default=None, help="Comma-separated variants (`0,1,2` for manip or `A,B,C,D` for sonic)")
    ap.add_argument("--seed", type=int, default=None, help="Random seed")
    ap.add_argument("--headless", action="store_true", help="Run fast headless physics without raytraced rendering")
    ap.add_argument("--max-attempts", type=int, default=3, help="Max attempts per episode in `collect` mode")
    ap.add_argument(
        "--camera-profile",
        choices=("auto", "lab_real2sim", "task_default"),
        default="auto",
        help="Scene camera extrinsics (`lab_real2sim` uses calibrated RealSense D435i hand-eye; `collect` defaults to `lab_real2sim`)",
    )
    ap.add_argument(
        "--state-mode",
        choices=("real8", "full22"),
        default="real8",
        help="Recorded state/action contract (`real8` = 8-D [q7, gripper_width_m] matching real_world/aligner.py)",
    )
    ap.add_argument(
        "--tactile-repr",
        choices=("diff", "raw"),
        default="diff",
        help="Primary tactile image stored in `tactile:pad_*` (`diff` = baseline-subtracted 128+gain*(I_t-I_0) for Sim2Real invariance)",
    )
    ap.add_argument("--tactile-diff-gain", type=float, default=2.0, help="Contrast gain for tactile diff images")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    ap.add_argument(
        "--width",
        type=int,
        default=None,
        help=(
            "Camera width [px]: dataset grid for `collect` (default 320), "
            "observer grid for `run` (default 640)"
        ),
    )
    ap.add_argument(
        "--height",
        type=int,
        default=None,
        help=(
            "Camera height [px]: dataset grid for `collect` (default 240), "
            "observer grid for `run` (default 480)"
        ),
    )
    ap.add_argument(
        "--spp",
        type=int,
        default=4,
        help="Observer PathTracing samples per pixel (`run` mode, default 4)",
    )
    ap.add_argument(
        "--samples-per-iteration",
        type=int,
        default=4,
        help="Samples one observer render step may consume (default 4)",
    )
    ap.add_argument(
        "--render-mode",
        choices=("PathTracing", "RealTimePathTracing"),
        default="PathTracing",
        help="Observer render mode (`run` mode, default PathTracing)",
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
        help=(
            "Cap a `run` preview at N control steps "
            "(default: the task duration)"
        ),
    )
    return ap


def _run_sonic(args: argparse.Namespace) -> int:
    import numpy as np

    from sensetwin.envs.sonic_bench import (
        evaluate_sonic_bench,
        get_sonic_scene,
        save_wav_pcm16,
        synthesize_sonic_variant,
    )
    from sensetwin.paths import REPO_ROOT

    if args.list:
        return _print_sonic_table()
    if args.mode == "eval":
        scenes = [args.task_id] if args.task_id else None
        rep = evaluate_sonic_bench(scenes=scenes)
        out_dir = args.out_dir or (REPO_ROOT / "outputs" / "sonic_bench")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "sonic_bench_report.json"
        out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[SenseTwin-SonicBench] Evaluated {rep['evaluated_scenes']} scenes ({rep['evaluated_variants']} variants) | "
            f"mean_envelope_corr={rep['mean_envelope_corr']:.4f} | silence_floor={rep['mean_silence_leakage_dbfs']:.1f} dBFS -> {out_json}"
        )
        return 0
    if args.mode in ("synth", "run"):
        if not args.task_id:
            print("Please provide a scene_id (e.g. `P1/01_tap`) for `sonic synth`.", file=sys.stderr)
            return 2
        sc = get_sonic_scene(args.task_id)
        v_list = (
            [x.strip().upper() for x in args.variants.split(",") if x.strip()]
            if args.variants
            else list(sc.variants.keys())
        )
        out_dir = args.out_dir or (REPO_ROOT / "outputs" / "sonic_bench" / sc.driver_stem)
        out_dir.mkdir(parents=True, exist_ok=True)
        for v in v_list:
            res = synthesize_sonic_variant(sc.scene_id, v)
            wav_p = save_wav_pcm16(out_dir / f"{sc.driver_stem}_{v}.wav", res["waveform"], sr=res["sr"])
            np.savez_compressed(out_dir / f"{sc.driver_stem}_{v}_mel64.npz", log_mel_64=res["log_mel_64"], sr=res["sr"])
            print(f"[{sc.scene_id}:{v}] {sc.variants[v].label_en:<24s} -> {wav_p}")
        return 0
    build_parser().print_help()
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.collection_v2 and (args.mode != "collect" or args.suite != "manip"):
        ap.error("--collection-v2 requires manip collect")
    if args.suite == "sonic":
        return _run_sonic(args)

    if args.list:
        return _print_manip_table()
    if not args.mode or not args.task_id:
        ap.print_help()
        return 2

    tasks = _load_manip_tasks()
    try:
        task = tasks[args.task_id]
    except KeyError:
        print(f"Unknown task_id {args.task_id!r}. Run `--list` to inspect all {len(tasks)} tasks.", file=sys.stderr)
        return 2
    tt = args.tactile_type or ("gelsight" if getattr(task, "robot_mode", "") == "aloha_bimanual" else "xense")

    if args.mode == "collect":
        from sensetwin.envs.sim2real_bench.collector import collect_benchmark_dataset

        v_list = [int(x.strip()) for x in args.variants.split(",") if x.strip()] if args.variants else None
        cam_prof = "lab_real2sim" if args.camera_profile == "auto" else args.camera_profile
        summary = collect_benchmark_dataset(
            task,
            num_episodes=args.episodes,
            collection_split=args.collection_v2,
            base_seed=1000 if args.seed is None else args.seed,
            headless=args.headless,
            out_dir=args.out_dir,
            max_attempts_per_ep=args.max_attempts,
            variant_ids=v_list,
            tactile_type=tt,
            tactile_repr=args.tactile_repr,
            tactile_diff_gain=args.tactile_diff_gain,
            state_mode=args.state_mode,
            camera_profile=cam_prof,
            camera_width=320 if args.width is None else args.width,
            camera_height=240 if args.height is None else args.height,
        )
        cnt_key = "passed_episodes" if args.headless else "saved_episodes"
        return 0 if summary.get(cnt_key, 0) >= args.episodes else 1

    from sensetwin.envs.sim2real_bench.harness import run_benchmark_task

    rep = run_benchmark_task(
        task,
        out_dir=args.out_dir,
        headless=args.headless,
        variant_id=args.variant,
        seed=args.seed,
        tactile_type=tt,
        camera_profile=args.camera_profile,
        width=640 if args.width is None else args.width,
        height=480 if args.height is None else args.height,
        spp=args.spp,
        samples_per_iteration=args.samples_per_iteration,
        render_mode=args.render_mode,
        denoise=args.denoise,
        max_steps=args.max_steps,
    )
    return 0 if rep["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
