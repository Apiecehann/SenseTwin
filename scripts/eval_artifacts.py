"""Evaluation rollout video and summary output."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from scripts.video_export import write_mp4

if TYPE_CHECKING:
    from scripts.eval_rollout import EvaluationRun
    from scripts.eval_setup import EvaluationSetup


def render_rollout(
    setup: EvaluationSetup,
    run: EvaluationRun,
) -> None:
    """Writes rollout video and a compact keyframe strip."""
    frames = run.rollout_frames
    if not frames:
        return
    write_mp4(frames, setup.out_dir / "eval_rollout.mp4", fps=setup.fps)
    _write_keyframes(frames, setup.out_dir / "eval_keyframes.png")


def write_evaluation_summary(
    setup: EvaluationSetup,
    run: EvaluationRun,
    started_at: float,
) -> dict[str, Any]:
    """Writes and prints the public evaluation summary."""
    summary = _summary_payload(setup, run, started_at)
    output = setup.out_dir / "eval_summary.json"
    output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _print_summary(summary)
    return summary


def _write_keyframes(
    frames: list[np.ndarray],
    output: Path,
) -> None:
    from PIL import Image

    indexes = np.linspace(
        0,
        len(frames) - 1,
        min(6, len(frames)),
        dtype=int,
    )
    tiles = [
        Image.fromarray(frames[index]).resize(
            (240, 180),
            Image.Resampling.BILINEAR,
        )
        for index in indexes
    ]
    strip = Image.new("RGB", (240 * len(tiles), 180))
    for index, tile in enumerate(tiles):
        strip.paste(tile, (index * 240, 0))
    strip.save(output)


def _summary_payload(
    setup: EvaluationSetup,
    run: EvaluationRun,
    started_at: float,
) -> dict[str, Any]:
    successes = sum(1 for trial in run.trials if trial["success"])
    return {
        "checkpoint": (
            None
            if setup.args.checkpoint is None
            else str(setup.args.checkpoint)
        ),
        "policy_config": (
            None
            if setup.args.policy_config is None
            else str(setup.args.policy_config)
        ),
        "policy_source": setup.source,
        "model": getattr(setup.model, "MODEL_NAME", "unknown"),
        "server": getattr(setup.model, "server_summary", None),
        "task": str(setup.args.task),
        "robot": str(setup.args.robot),
        "sensors": list(setup.model.sensors.encoder_summary()),
        "chunk_execution": {
            "policy": setup.controller.execution_policy,
            "prediction_steps": setup.prediction_steps,
            "execution_steps": setup.execution_steps,
            "uses_default_execute_steps": (
                setup.args.chunk_execute_steps is None
            ),
        },
        "num_envs": int(setup.cfg.scene.num_envs),
        "waves": int(run.wave_index),
        "model_plans": int(getattr(setup.controller, "plans", 0)),
        "episodes": len(run.trials),
        "successes": successes,
        "success_rate": round(
            successes / max(len(run.trials), 1),
            4,
        ),
        "seed_policy": "start_seed + trial_index",
        "mean_return": round(
            float(
                np.mean([trial["return"] for trial in run.trials])
            ),
            3,
        ),
        "mean_steps": round(
            float(
                np.mean([trial["steps"] for trial in run.trials])
            ),
            1,
        ),
        "trials": run.trials,
        "elapsed_s": round(time.monotonic() - started_at, 2),
    }


def _print_summary(summary: dict[str, Any]) -> None:
    print(
        f"[sensetwin.eval] DONE: success={summary['successes']}"
        f"/{summary['episodes']} "
        f"({summary['success_rate'] * 100:.1f}%) | "
        f"mean_return={summary['mean_return']:.2f} | "
        f"mean_steps={summary['mean_steps']:.1f} | "
        f"elapsed={summary['elapsed_s']}s",
        flush=True,
    )
