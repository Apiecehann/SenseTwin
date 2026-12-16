"""Unified CLI for SenseTwin-Bench (Sim-26: 26 manipulation tasks) and SenseTwin-SonicBench (91 physical-acoustic scenes)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sensetwin.envs.sim2real_bench import resolve_task, tasks_by_track
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import PILOTS


def _print_manip_table():
    for track, tasks in tasks_by_track().items():
        print(f"[{track}]")
        for task in tasks:
            print(f"  {task.code} {task.task_id:36s} {task.mode:9s} {task.version}")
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


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("manip", "sonic"), default="manip")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("mode", nargs="?", choices=("run", "collect", "audit", "synth", "eval"))
    parser.add_argument("task_id", nargs="?", help="Exact task ID or code such as A04")
    parser.add_argument("--root", type=Path, help="Prepared task bundle (SENSETWIN_TASK_ROOT)")
    parser.add_argument("--case", type=int, default=0, help="Zero-based current design index")
    parser.add_argument("--out-dir", type=Path, help="New output directory for raw expert data")
    parser.add_argument("--resume", action="store_true", help="Reuse verified pilot evidence for this case")
    parser.add_argument("--pad-pilot", choices=("g1-face",), help="T05 G1 contact geometry trial, regular case 0")
    parser.add_argument("--arm-pilot", choices=tuple(PILOTS.values()), help="Single-case FR3 (O02, T02, T03), Panda (A01, A02, A03, A04, O01) or PiPER (A05, O05) pilot")
    parser.add_argument("--variants", help="Comma-separated SonicBench variants")
    return parser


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
    if args.suite == "sonic":
        return _run_sonic(args)
    if args.list:
        return _print_manip_table()
    if args.mode == "audit":
        from sensetwin.envs.sim2real_bench.current import bundle_root, verify

        print(json.dumps(verify(bundle_root(args.root), {"team", "native", "geometry", "audio"})))
        return 0
    if args.mode not in {"run", "collect"} or not args.task_id:
        ap.error("Use --list, audit, run TASK or collect TASK")
    if args.variants:
        ap.error("--variants is only available with --suite sonic")
    try:
        task = resolve_task(args.task_id)
    except KeyError as exc:
        ap.error(str(exc))
    if args.pad_pilot and (args.mode != "collect" or task.code != "T05" or args.case != 0):
        ap.error("--pad-pilot requires collect T05 case 0")
    if args.arm_pilot and (args.mode != "collect" or PILOTS.get(task.code) != args.arm_pilot):
        ap.error("--arm-pilot requires the matching collection task")
    if args.mode == "collect" and task.mode != "simulate":
        ap.error(f"{task.code} is restricted to playback")
    if not args.out_dir:
        ap.error("Supply --out-dir with a new directory")
    if args.mode == "collect":
        from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect

        status = collect(task, args.out_dir, case=args.case, root=args.root, resume=args.resume,
                         arm_pilot=args.arm_pilot, pad_pilot=args.pad_pilot)
        print(json.dumps(status, ensure_ascii=False))
        return 0 if status["stage"] == "pilot_readback" else 2
    if args.resume:
        ap.error("--resume only applies to collect")
    result = task.run(args.out_dir, case=args.case, root=args.root)
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result["passed"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
