#!/usr/bin/env python3
"""Closed-loop GPU Multimodal Policy Evaluator on Lab-Real2Sim for SenseTwin.

Loads ANY checkpoint trained by `scripts/train.py` (RGB-only, RGB+PointCloud, RGB+Tactile,
Full Multimodal ACT or Diffusion Policy), wraps it in OSL's native `ModelController`, runs
batched held-out closed-loop rollouts on `Lab-Real2Sim`, and saves metrics + rollout video.

Example (run from repository root):
    PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=. .venv/bin/python scripts/eval.py \
      --checkpoint outputs/train_rgb_pc/checkpoint.pt \
      --task OSL-CubePlate-Franka-Warp-v0 --robot franka_robotiq_gelsight \
      --renderer newton-warp --width 160 --height 120 --no-second-scene \
      --episodes 8 --num-envs 4 --seed 1000 --out outputs/eval_rgb_pc
"""
from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
_ROOT = str(_Path(__file__).resolve().parents[1])
if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)
from scripts._cuda_env import ensure_venv_cuda_ld_path as _ensure_cuda; _ensure_cuda()

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_TOOLS_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if p != _TOOLS_DIR]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate a trained multimodal OSL checkpoint closed-loop on Lab-Real2Sim."
    )
    p.add_argument("--checkpoint", type=Path, required=True, help="Trained policy checkpoint (.pt) from scripts/train.py.")
    p.add_argument("--task", type=str, default="SenseTwin-PegInsert-v0", help="Registered SenseTwin task ID.")
    p.add_argument("--robot", type=str, default="franka_robotiq_gelsight", help="Robot profile.")
    p.add_argument("--scenery", type=str, default="lab-real2sim", help="Scenery name.")
    from sensetwin.sensors.presets import add_lab_sensor_args

    add_lab_sensor_args(p, default_width=160, default_height=120, include_toggles=False)
    p.add_argument("--num-envs", type=int, default=4, help="Parallel eval environments.")
    p.add_argument("--episodes", type=int, default=8, help="Total held-out evaluation trials.")
    p.add_argument("--max-steps", type=int, default=320, help="Maximum control steps per rollout.")
    p.add_argument("--seed", type=int, default=1000, help="Base held-out evaluation seed.")
    p.add_argument(
        "--chunk-execute-steps",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Execute N actions from each M-step prediction before replanning "
        "(default: ceil(M / 2); N=M is complete open-loop)",
    )
    p.add_argument("--device", type=str, default="cuda", help="Inference device (cuda/cpu).")
    p.add_argument("--out", type=Path, default=Path("outputs/osl_eval"), help="Output directory for metrics & rollout MP4.")
    return p


def _write_mp4(frames: list[np.ndarray], out_mp4: Path, fps: float = 30.0) -> None:
    if not frames:
        return
    h, w, _ = frames[0].shape
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            (__import__("shutil").which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()),
            "-nostdin", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
            "-i", "pipe:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    proc.wait()


def evaluate_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    from sensetwin.sensors.audio.audio_sensor import audio_entity_name
    from sensetwin.sensors.vision.camera import camera_entity_name
    from sensetwin.sensors.vision.camera_sample import frames_from_sensor
    from sensetwin.sensors.presets import lab_real2sim_entries
    from sensetwin.learning.policies import (
        ModelController,
        default_execute_steps,
        load_policy,
    )
    from sensetwin.runtime.execution import WaveExecution, WaveHooks
    from sensetwin.runtime.trial_reset import reset_trials
    from sensetwin.runtime.trials import TrialPlan
    from sensetwin.envs.registry import load_cfg, load_env, register_all

    register_all()
    t0 = time.monotonic()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    num_envs = max(1, min(int(args.num_envs), int(args.episodes)))
    cfg = load_cfg(args.task)()
    cfg.scene.num_envs = num_envs
    cfg.sim.render_interval = cfg.decimation
    cfg.scenery = "" if (str(args.renderer) == "newton_warp" and str(args.scenery) == "lab-real2sim") else str(args.scenery)
    cfg.robot = str(args.robot)
    cfg.sensors.renderer = str(args.renderer)
    cfg.sensors.modalities = ("rgb",)
    cfg.sensors.record_samples = True
    cfg.sensors.force_observe = True
    cfg.sensors.depth_profile = str(args.depth_profile)
    cfg.sensors.pad_coupling = "coupled"
    cfg.sensors.entries = lab_real2sim_entries(
        robot=str(args.robot),
        renderer=str(args.renderer),
        width=int(args.width),
        height=int(args.height),
        include_wrist=not args.no_wrist,
        include_second_scene=not args.no_second_scene,
        include_tactile=True,
        include_audio=True,
        tactile_renderer="vbts",
        tactile_width=int(args.tactile_width),
        tactile_height=int(args.tactile_height),
    )
    env = load_env(args.task)(cfg=cfg)
    fps = float(round(1.0 / (float(cfg.sim.dt) * float(cfg.decimation)), 3))

    observed_cam = env.spec.observations.camera()
    model = load_policy(
        str(args.checkpoint),
        device=str(args.device),
        spec_hash=env.spec.spec_hash(),
        cameras=() if observed_cam is None else tuple(observed_cam.terms),
    )
    if (
        args.chunk_execute_steps is not None
        and args.chunk_execute_steps > int(model.chunk_size)
    ):
        env.close()
        raise ValueError(
            f"--chunk-execute-steps {args.chunk_execute_steps} exceeds the "
            f"model chunk {model.chunk_size}"
        )
    controller = ModelController(
        model,
        groups=model.groups,
        execute_steps=args.chunk_execute_steps,
    )
    prediction_steps = int(model.chunk_size)
    execution_steps = int(
        args.chunk_execute_steps
        if args.chunk_execute_steps is not None
        else default_execute_steps(prediction_steps)
    )
    print(
        f"[sensetwin.eval] Loaded {args.checkpoint.name} | groups={list(model.groups)} | "
        f"sensors={list(model.sensors.encoder_summary())} | num_envs={num_envs} trials={args.episodes}",
        flush=True,
    )

    trials: list[dict[str, Any]] = []
    rollout_frames: list[np.ndarray] = []
    trial_plan = TrialPlan(int(args.seed), trials=int(args.episodes))
    wave = 0
    while not trial_plan.done:
        pairs = trial_plan.assign(
            num_envs=num_envs,
            running={},
            barrier=True,
        )
        if not pairs:
            break
        reset_trials(env, pairs, seed_of=trial_plan.seed_of)
        env.drain_episodes()
        controller.reset()
        if "mic" in cfg.sensors.audio_observe:
            env.scene[audio_entity_name("mic")].reset_traces()

        assignments = {
            env_id: (
                trial,
                trial_plan.seed_of(trial),
            )
            for env_id, trial in pairs
        }
        active = [env_id in assignments for env_id in range(num_envs)]
        ep_ret = [0.0] * num_envs
        def capture(step: int) -> None:
            if wave == 0 and active[0]:
                rgb_one, _ = frames_from_sensor(
                    env.scene[camera_entity_name("scene")],
                    env_ids=(0,),
                )
                arr = rgb_one[0]
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                rollout_frames.append(arr[..., :3].copy())

        def update_reward(
            _action: Any,
            _capture: Any,
            step_result: Any,
            _step: int,
        ) -> None:
            _, rewards, _, _, _ = step_result
            r_np = rewards.detach().cpu().numpy() if hasattr(rewards, "detach") else np.asarray(rewards)
            for e in range(num_envs):
                if active[e]:
                    ep_ret[e] += float(r_np[e])

        def finish_episode(fin: dict[str, Any], step: int) -> None:
            e_id = int(fin["env_id"])
            if not active[e_id]:
                return
            active[e_id] = False
            trial, trial_seed = assignments[e_id]
            success = bool(fin.get("success", False))
            trial_plan.report(trial, success)
            if len(trials) < int(args.episodes):
                trials.append(
                    {
                        "trial": trial,
                        "wave": wave,
                        "env_id": e_id,
                        "seed": trial_seed,
                        "success": success,
                        "steps": int(fin.get("steps", step + 1)),
                        "return": round(
                            float(fin.get("total_return", ep_ret[e_id])),
                            3,
                        ),
                    }
                )

        WaveExecution(
            env,
            max_steps=int(args.max_steps),
            hooks=WaveHooks(
                action=lambda: controller.act(env),
                before_step=capture,
                after_step=update_reward,
                episode=finish_episode,
                done=lambda: not any(active),
            ),
        ).run()

        for e_id in range(num_envs):
            if active[e_id]:
                trial, trial_seed = assignments[e_id]
                trial_plan.report(trial, False)
                trials.append(
                    {
                        "trial": trial,
                        "wave": wave,
                        "env_id": e_id,
                        "seed": trial_seed,
                        "success": False,
                        "steps": int(args.max_steps),
                        "return": round(float(ep_ret[e_id]), 3),
                    }
                )
        wave += 1

    env.close()
    if rollout_frames:
        _write_mp4(rollout_frames, out_dir / "eval_rollout.mp4", fps=fps)
        from PIL import Image
        idxs = np.linspace(0, len(rollout_frames) - 1, min(6, len(rollout_frames)), dtype=int)
        tiles = [Image.fromarray(rollout_frames[i]).resize((240, 180), Image.Resampling.BILINEAR) for i in idxs]
        strip = Image.new("RGB", (240 * len(tiles), 180))
        for k, tile in enumerate(tiles):
            strip.paste(tile, (k * 240, 0))
        strip.save(out_dir / "eval_keyframes.png")

    n_succ = sum(1 for t in trials if t["success"])
    summary = {
        "checkpoint": str(args.checkpoint),
        "task": str(args.task),
        "robot": str(args.robot),
        "sensors": list(model.sensors.encoder_summary()),
        "chunk_execution": {
            "policy": controller.execution_policy,
            "prediction_steps": prediction_steps,
            "execution_steps": execution_steps,
            "uses_default_execute_steps": args.chunk_execute_steps is None,
        },
        "episodes": len(trials),
        "successes": n_succ,
        "success_rate": round(n_succ / max(len(trials), 1), 4),
        "seed_policy": "start_seed + trial_index",
        "mean_return": round(float(np.mean([t["return"] for t in trials])), 3),
        "mean_steps": round(float(np.mean([t["steps"] for t in trials])), 1),
        "trials": trials,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[sensetwin.eval] DONE: success={n_succ}/{len(trials)} ({summary['success_rate']*100:.1f}%) | "
        f"mean_return={summary['mean_return']:.2f} | mean_steps={summary['mean_steps']:.1f} | "
        f"elapsed={summary['elapsed_s']}s",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        evaluate_checkpoint(args)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
