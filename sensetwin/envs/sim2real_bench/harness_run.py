"""Run the Bench preview loop and write its presentation record."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .benchmark_scripted import controller_step, outcome, set_context
from .benchmark_scripted import prepare_script
from .episode_audit import EpisodeAudit
from .harness_io import Mp4PipeWriter
from .harness_profile import stage
from sensetwin.envs.sensed import read_sensed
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
    write_views,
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
    with stage("reset"):
        env.reset(seed=int(seed or 0), env_ids=[0])
        ctx = prepare_script(env, headless)
        controller = task.controller_factory(ctx)
        ready = bool(getattr(ctx, "tabletop_ready", False))
        env.settle(8, render=ready and not headless)
        env.enable_contact_audio()
    audit = EpisodeAudit(ctx)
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
    with ExitStack() as outputs:
        _open_views(
            state, outputs, observer, layout, output, ready, env, specs,
        )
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
            audit.motion.sample(ctx.phase)
            if diverged or step >= getattr(ctx, "episode_end_step", steps):
                break
    success, metrics = outcome(task, ctx, diverged, controller)
    success = audit.finish(success, metrics)
    state.total_steps = len(state.times)
    state.friction = env.drain_contact_work()
    with stage("driver_save"):
        state.finish(output, task, ctx.custom_events)
    _save_automatic_contacts(env, output)
    return {
        "success": bool(success),
        "metrics": metrics,
        "events": list(ctx.custom_events),
        "state": state,
    }


def _open_views(state, outputs, observer, layout, output, ready, env, specs):
    if state.writer is None:
        return
    outputs.callback(close_writer, state.writer)
    state.view_writers = {}
    order = _view_order(observer)
    width, height = layout.tile_width, layout.tile_height
    _open_streams(order, output, width, height, state, outputs)
    state.camera_strip = Mp4PipeWriter(
        output / "multiview_preview.mp4", width * len(order), height,
    )
    outputs.callback(close_writer, state.camera_strip)
    if ready:
        with stage("initial_sensed"):
            read_sensed(env, specs)
        with stage("initial_observer"):
            frames = read_observer(env, observer, env.cfg.benchmark_render)
        with stage("initial_diagnostics"):
            _save_initial(frames, order, output)
        state.ready_frames = frames


def _open_streams(order, output, width, height, state, outputs):
    for view in order:
        label = "third_view" if view == "scene" else view
        path = output / f"{label}_{width}x{height}.mp4"
        stream = Mp4PipeWriter(path, width, height)
        state.view_writers[view] = stream
        outputs.callback(close_writer, stream)


def _view_order(observer):
    if "wrist_left" in observer.paths:
        return ("wrist_left", "scene", "wrist_right")
    return ("scene", "wrist")


def _save_initial(frames, order, output):
    Image.fromarray(frames["scene"]).save(output / "keyframe_start.png")
    initial = [frames[view] for view in order]
    strip = Image.fromarray(np.concatenate(initial, axis=1))
    strip.save(output / "keyframe_multiview_start.png")
    if "wrist" in frames:
        wrist = Image.fromarray(frames["wrist"])
        wrist.save(output / "keyframe_wrist_start.png")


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
    with stage("advance"):
        env.advance(render=not headless)
    with stage("driver_sample"):
        impacts, slip = env.drain_contact_audio()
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
    sensed = None
    if specs is not None:
        with stage("sensed"):
            sensed = read_sensed(env, specs)
    capture_step(
        env,
        state,
        sensed,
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
        with stage("observer"):
            frames = read_observer(env, observer, env.cfg.benchmark_render)
        write_montage(state, frames, tactile, layout)
        write_views(state, frames)
    with stage("diagnostics"):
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


def close_writer(writer: Any | None) -> None:
    """Closes the montage writer when the preview has one."""
    if writer is not None:
        with stage("ffmpeg_close"):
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
