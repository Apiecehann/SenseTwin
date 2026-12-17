"""Run the Bench preview loop and write its presentation record."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sensetwin.envs.sensed import read_sensed
from sensetwin.envs.sim2real_bench.collector_record import (
    enable_contact_audio,
    read_contact_audio,
)
from sensetwin.envs.sim2real_bench.harness_capture import (
    activity,
    capture_visuals,
    entity_positions,
    force_peaks,
    object_speed,
)
from sensetwin.envs.sim2real_bench.harness_env import (
    VIDEO_FILE,
    make_sensed_specs,
    make_writer,
    total_steps,
)
from sensetwin.envs.sim2real_bench.harness_observer import (
    pad_names,
    read_observer,
    read_tactile,
    write_montage,
)
from sensetwin.envs.sim2real_bench.harness_state import PreviewState

PRESENTATION_FILE: str = "presentation.json"
"""The render statement and montage layout written beside the video."""


def execute_preview(
    env: Any,
    task: Any,
    *,
    output: Path,
    headless: bool,
    seed: int | None,
    tactile_type: str,
    observer: Any | None,
    layout: Any,
    max_steps: int | None,
) -> dict[str, Any]:
    """Runs one scripted demonstration and returns its outcome buffers."""
    env.reset(seed=int(seed or 0), env_ids=[0])
    env.settle(8)
    enable_contact_audio(env)
    ctx = env.context(0)
    controller = task.controller_factory(ctx)
    steps = total_steps(task, max_steps)
    writer = make_writer(output, layout, headless)
    state = PreviewState(
        writer=writer,
        total_steps=steps,
        tactile_type=tactile_type,
    )
    previous = entity_positions(env)
    specs = make_sensed_specs(env, headless)
    diverged = False
    for step in range(steps):
        set_context(ctx, step)
        diverged = run_step(
            env,
            controller,
            ctx,
            state,
            previous,
            specs,
            output,
            step=step,
            headless=headless,
            observer=observer,
            layout=layout,
        )
        if diverged:
            break
    close_writer(writer)
    success, metrics = outcome(task, ctx, diverged, controller)
    state.finish(output, task, ctx.custom_events)
    _save_automatic_contacts(env, output)
    return {
        "success": bool(success),
        "metrics": metrics,
        "events": list(ctx.custom_events),
        "state": state,
    }


def _save_automatic_contacts(env: Any, output: Path) -> None:
    sensors = getattr(getattr(env, "cfg", None), "sensors", None)
    enabled = getattr(sensors, "automatic_contacts", None) is not None
    if enabled:
        env.save_automatic_contacts(output / "automatic_contacts.npz")


def run_step(
    env: Any,
    controller: Any,
    ctx: Any,
    state: PreviewState,
    previous: Any,
    specs: dict[str, Any] | None,
    output: Path,
    *,
    step: int,
    headless: bool,
    observer: Any | None,
    layout: Any,
) -> bool:
    """Runs one control step and captures its artifacts."""
    if controller_step(controller, ctx):
        return True
    env.advance(render=not headless)
    impacts, slip = read_contact_audio(env)
    state.contact_impacts.extend(impacts)
    pair, pads = force_peaks(env)
    speed = object_speed(env, previous)
    active = activity(ctx, max(pair.values(), default=0.0), speed, slip)
    state.append_driver(
        ctx,
        pair=max(pair.values(), default=0.0),
        speed=speed,
        active=active,
    )
    capture_step(
        env,
        state,
        read_sensed(env, specs) if specs is not None else None,
        output,
        step,
        pair,
        pads,
        headless=headless,
        observer=observer,
        layout=layout,
    )
    return False


def capture_step(
    env: Any,
    state: PreviewState,
    sensed: dict[str, Any] | None,
    output: Path,
    step: int,
    pair: dict[str, float],
    pads: dict[str, float],
    *,
    headless: bool,
    observer: Any | None,
    layout: Any,
) -> None:
    """Writes the observer montage and the preview's keyframe artifacts."""
    if sensed is None:
        return
    force = max(pair.values(), default=0.0)
    tactile = read_tactile(env, force, pads)
    if not headless and layout is not None and observer is not None:
        frames = read_observer(env, observer, env.cfg.benchmark_render)
        write_montage(state, frames, tactile, layout)
    capture_visuals(
        env,
        state,
        sensed,
        output,
        step,
        pair=force,
        pads=pads,
        tactile=tactile,
    )


def controller_step(controller: Any, ctx: Any) -> bool:
    """Steps one scripted controller and reports a divergence."""
    try:
        controller.step(ctx)
    except (ValueError, RuntimeError) as error:
        text = str(error).lower()
        if "not finite" in text or "nan" in text:
            return True
        raise
    return bool(getattr(controller, "failed", False))


def set_context(ctx: Any, step: int) -> None:
    """Writes the control clock a controller reads."""
    ctx.step_idx = step
    ctx.time_s = step / 30.0
    ctx.custom_activity = 0.0
    ctx.custom_speed = 0.0


def outcome(
    task: Any,
    ctx: Any,
    diverged: bool,
    controller: Any,
) -> tuple[bool, dict[str, Any]]:
    """Returns the task's success and metrics for the finished preview."""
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


def close_writer(writer: Any | None) -> None:
    """Closes the montage writer when the preview has one."""
    if writer is not None:
        writer.close()


def write_presentation(
    output: Path,
    task: Any,
    env: Any,
    layout: Any,
    observer: Any | None,
    state: PreviewState,
    document: dict[str, Any],
) -> None:
    """Writes the montage's dimensions, layout, views and render statement."""
    payload = {
        "task": task.task_id,
        "video": VIDEO_FILE,
        "width": layout.width,
        "height": layout.height,
        "layout": layout.describe(),
        "views": list(env.cfg.sensors.views),
        "observer_products": (
            observer.describe() if observer is not None else {}
        ),
        "tactile": list(pad_names(env)),
        "render": document["render"],
        "frames": int(state.writer.frames if state.writer else 0),
        "fps": 30,
        "success": bool(document.get("success")),
        "metrics": document.get("metrics", {}),
    }
    (output / PRESENTATION_FILE).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
