"""Scripted preview execution over the native Bench environment."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from sensetwin.envs.sensed import read_sensed, sensed_specs
from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.harness_assets import (
    OUT_ROOT,
    normalize_tactile_type,
)
from sensetwin.envs.sim2real_bench.harness_capture import (
    activity,
    capture_visuals,
    entity_positions,
    force_peaks,
    object_speed,
)
from sensetwin.envs.sim2real_bench.harness_io import Mp4PipeWriter
from sensetwin.envs.sim2real_bench.harness_state import (
    PreviewState,
    report,
)


def run_preview(
    task: Any,
    *,
    out_root: Path = OUT_ROOT,
    out_dir: Path | None = None,
    headless: bool = False,
    variant_id: int = 0,
    seed: int | None = None,
    tactile_type: str = "xense",
) -> dict[str, Any]:
    """Runs one scripted demonstration and writes its report."""
    tactile_kind = normalize_tactile_type(tactile_type)
    started = time.monotonic()
    output = out_dir or (out_root / task.task_id)
    output.mkdir(parents=True, exist_ok=True)
    env = _build_env(task, variant_id, headless, tactile_kind)
    try:
        result = _execute_preview(
            env,
            task,
            output=output,
            headless=headless,
            seed=seed,
            tactile_type=tactile_kind,
        )
    finally:
        env.close()
    document = report(task, result, tactile_type=tactile_kind)
    document["elapsed_s"] = round(time.monotonic() - started, 2)
    if not headless:
        (output / "metrics.json").write_text(
            json.dumps(document, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    _print_report(task, headless, tactile_kind, document)
    return document


def _build_env(
    task: Any,
    variant_id: int,
    headless: bool,
    tactile_type: str,
) -> BenchmarkEnv:
    cfg = benchmark_cfg(
        task,
        num_envs=1,
        variant_id=int(variant_id),
        width=int(task.video_width),
        height=int(task.video_height),
        tactile_type=tactile_type,
        device="cuda:0",
        include_cameras=not headless,
        include_wrist=True,
    )
    return BenchmarkEnv(cfg)


def _execute_preview(
    env: BenchmarkEnv,
    task: Any,
    *,
    output: Path,
    headless: bool,
    seed: int | None,
    tactile_type: str,
) -> dict[str, Any]:
    env.reset(seed=int(seed or 0), env_ids=[0])
    env.settle(8)
    ctx = env.context(0)
    controller = task.controller_factory(ctx)
    total_steps = int(round(task.duration_s * 30.0))
    writer = _make_writer(task, output, headless)
    state = PreviewState(
        writer=writer,
        total_steps=total_steps,
        tactile_type=tactile_type,
    )
    previous = entity_positions(env)
    specs = _make_sensed_specs(env, headless)
    diverged = False
    for step in range(total_steps):
        _set_context(ctx, step)
        diverged = _run_step(
            env,
            controller,
            ctx,
            state,
            previous,
            specs,
            output,
            step=step,
            headless=headless,
        )
        if diverged:
            break
    _close_writer(writer)
    success, metrics = _outcome(task, ctx, diverged, controller)
    state.finish(output, task, ctx.custom_events)
    return {
        "success": bool(success),
        "metrics": metrics,
        "events": list(ctx.custom_events),
        "state": state,
    }


def _make_writer(
    task: Any,
    output: Path,
    headless: bool,
) -> Mp4PipeWriter | None:
    if headless:
        return None
    return Mp4PipeWriter(
        output / "video_silent.mp4",
        task.video_width,
        task.video_height,
        fps=30,
    )


def _make_sensed_specs(
    env: BenchmarkEnv,
    headless: bool,
) -> dict[str, Any] | None:
    if headless:
        return None
    return sensed_specs(env, modalities=("rgb", "depth"))


def _close_writer(writer: Mp4PipeWriter | None) -> None:
    if writer is not None:
        writer.close()


def _run_step(
    env: BenchmarkEnv,
    controller: Any,
    ctx: Any,
    state: PreviewState,
    previous: Any,
    specs: dict[str, Any] | None,
    output: Path,
    *,
    step: int,
    headless: bool,
) -> bool:
    if _controller_step(controller, ctx):
        return True
    env.advance(render=not headless)
    pair, pads = force_peaks(env)
    speed = object_speed(env, previous)
    active = activity(ctx, max(pair.values(), default=0.0), speed)
    state.append_driver(
        ctx,
        pair=max(pair.values(), default=0.0),
        speed=speed,
        active=active,
    )
    _capture_step(
        env,
        state,
        read_sensed(env, specs) if specs is not None else None,
        output,
        step,
        pair,
        pads,
    )
    return False


def _controller_step(controller: Any, ctx: Any) -> bool:
    try:
        controller.step(ctx)
    except (ValueError, RuntimeError) as error:
        text = str(error).lower()
        if "not finite" in text or "nan" in text:
            return True
        raise
    return bool(getattr(controller, "failed", False))


def _capture_step(
    env: BenchmarkEnv,
    state: PreviewState,
    sensed: dict[str, Any] | None,
    output: Path,
    step: int,
    pair: dict[str, float],
    pads: dict[str, float],
) -> None:
    if sensed is None:
        return
    capture_visuals(
        env,
        state,
        sensed,
        output,
        step,
        pair=max(pair.values(), default=0.0),
        pads=pads,
    )


def _set_context(ctx: Any, step: int) -> None:
    ctx.step_idx = step
    ctx.time_s = step / 30.0
    ctx.custom_activity = 0.0
    ctx.custom_speed = 0.0


def _outcome(
    task: Any,
    ctx: Any,
    diverged: bool,
    controller: Any,
) -> tuple[bool, dict[str, Any]]:
    if getattr(controller, "failed", False):
        return False, {
            "controller_failed": True,
            "reason": str(controller.failure),
            "step": int(ctx.step_idx),
            "phase": str(ctx.phase),
        }
    if diverged:
        return False, {
            "sim_diverged": True,
            "step": int(ctx.step_idx),
            "phase": str(ctx.phase),
        }
    return task.check_success(ctx)


def _print_report(
    task: Any,
    headless: bool,
    tactile_type: str,
    document: dict[str, Any],
) -> None:
    mode = "HEADLESS" if headless else f"DONE({tactile_type})"
    print(
        f"[{task.task_id}] {mode} success={document['success']} "
        f"pc={document['pointcloud_3d_pts']} "
        f"tac={document['tactile_peak_indent_mm']:.2f}mm/"
        f"{document['tactile_peak_area_mm2']:.0f}mm2 "
        f"peakF={document['peak_force_n']:.2f}N "
        f"impulses={document['impulse_count']} "
        f"elapsed={document['elapsed_s']}s "
        f"metrics={document['metrics']}",
        flush=True,
    )
