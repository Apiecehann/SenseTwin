"""Scripted collection over the native Bench environment."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .episode_appearance import prepare_episode_views
from .episode_audit import EpisodeAudit
from sensetwin.envs.sensed import read_sensed, sensed_specs
from sensetwin.envs.sim2real_bench.benchmark_render import render_metadata
from sensetwin.envs.sim2real_bench.collector_capture import capture_step
from sensetwin.envs.sim2real_bench.collector_entities import (
    activity,
    entity_positions,
    force_peaks,
    is_divergence,
    object_speed,
)
from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture
from sensetwin.envs.sim2real_bench.collector_record import (
    enable_contact_audio,
    read_contact_audio,
    record_success,
)
from sensetwin.envs.sim2real_bench.collector_runtime_report import (
    attempt_summary,
    print_attempt,
)

CONTROL_HZ = 30


def run_collection_variant(
    env: Any,
    task: Any,
    *,
    need: int,
    episode_offset: int = 0,
    variant_id: int,
    base_seed: int,
    max_attempts_per_ep: int,
    out_dir: Path,
    driver_dir: Path,
    writer: Any | None,
    headless: bool,
    pc_points: int,
    tactile_type: str,
    record_tactile: bool,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Collects successful episodes for one built geometry variant."""
    collected = 0
    attempts = 0
    summaries: list[dict[str, Any]] = []
    limit = need * int(max_attempts_per_ep)
    while collected < need and attempts < limit:
        seed = base_seed + variant_id * 10000 + attempts
        attempts += 1
        result = _run_attempt(
            env,
            task,
            seed=seed,
            headless=headless,
            pc_points=pc_points,
            record_tactile=record_tactile,
        )
        summaries.append(
            attempt_summary(
                env,
                result,
                attempts=attempts,
                collected=_collected_index(writer, episode_offset, collected),
                variant_id=variant_id,
                seed=seed,
            )
        )
        print_attempt(
            task,
            result,
            variant_id=variant_id,
            seed=seed,
            collected=collected,
            need=need,
        )
        if result["success"]:
            _record_successful_attempt(
                env, writer, task, result,
                index=episode_offset + collected,
                driver_dir=driver_dir, out_dir=out_dir,
                tactile_type=tactile_type)
            collected += 1
    return collected, attempts, summaries


def _collected_index(writer: Any, offset: int, collected: int) -> int | None:
    return None if writer is None else offset + collected


def _record_successful_attempt(
    env: Any, writer: Any, task: Any, result: dict[str, Any], *,
    index: int, driver_dir: Path, out_dir: Path, tactile_type: str,
) -> None:
    _save_automatic_contacts(env, driver_dir, index)
    _record_result(
        writer, task, result, index=index, driver_dir=driver_dir,
        out_dir=out_dir, tactile_type=tactile_type)


def _save_automatic_contacts(env: Any, driver_dir: Path, index: int) -> None:
    sensors = getattr(getattr(env, "cfg", None), "sensors", None)
    enabled = getattr(sensors, "automatic_contacts", None) is not None
    if enabled:
        path = driver_dir / f"ep_{index:04d}_automatic_contacts.npz"
        env.save_automatic_contacts(path)


def _record_result(
    writer: Any | None,
    task: Any,
    result: dict[str, Any],
    *,
    index: int,
    driver_dir: Path,
    out_dir: Path,
    tactile_type: str,
) -> None:
    if writer is None:
        return
    record_success(
        writer,
        task,
        result,
        index=index,
        control_hz=CONTROL_HZ,
        driver_dir=driver_dir,
        out_dir=out_dir,
        tactile_type=tactile_type,
    )


def _run_attempt(
    env: Any,
    task: Any,
    *,
    seed: int,
    headless: bool,
    pc_points: int,
    record_tactile: bool,
) -> dict[str, Any]:
    started = time.monotonic()
    env.reset(seed=seed, env_ids=[0])
    ctx = env.context(0)
    ctx.scripted = True
    if not headless:
        prepare_episode_views(env, ctx.ep_spec)
    controller = task.controller_factory(ctx)
    env.settle(8)
    enable_contact_audio(env)
    audit = EpisodeAudit(ctx)
    capture = EpisodeCapture(contract=env.sim2real_contract)
    capture.render = render_metadata(
        env.cfg,
        tactile_type=env._tactile_type(),
    )
    times: list[float] = []
    forces: list[float] = []
    speeds: list[float] = []
    activities: list[float] = []
    impacts: list[Any] = []
    previous = entity_positions(env)
    specs = sensed_specs(env, modalities=("rgb", "depth"))
    diverged = False
    total_steps = int(round(task.duration_s * CONTROL_HZ))
    for step in range(total_steps):
        ctx.step_idx = step
        ctx.time_s = step / float(CONTROL_HZ)
        ctx.custom_activity = 0.0
        ctx.custom_speed = 0.0
        diverged = _run_step(
            env,
            controller,
            ctx,
            capture,
            times,
            forces,
            speeds,
            activities,
            impacts,
            previous,
            specs,
            headless=headless,
            pc_points=pc_points,
            record_tactile=record_tactile,
            step=step,
        )
        audit.motion.sample(ctx.phase)
        if diverged or step >= getattr(ctx, "episode_end_step", total_steps):
            break
    success, metrics = _outcome(
        env,
        task,
        ctx,
        diverged,
        controller,
    )
    success = audit.finish(success, metrics)
    return {
        "success": bool(success),
        "metrics": metrics,
        "elapsed_s": round(time.monotonic() - started, 2),
        "capture": capture,
        "times": np.asarray(times, dtype=np.float64),
        "forces": np.asarray(forces, dtype=np.float64),
        "speeds": np.asarray(speeds, dtype=np.float64),
        "activities": np.asarray(activities, dtype=np.float64),
        "impacts": impacts,
        "events": list(ctx.custom_events),
        "seed": seed,
        "spec": ctx.ep_spec,
    }


def _run_step(
    env: Any,
    controller: Any,
    ctx: Any,
    capture: EpisodeCapture,
    times: list[float],
    forces: list[float],
    speeds: list[float],
    activities: list[float],
    impacts: list[Any],
    previous: dict[str, Any],
    specs: dict[str, Any],
    *,
    headless: bool,
    pc_points: int,
    record_tactile: bool,
    step: int,
) -> bool:
    if _controller_step(controller, ctx):
        return True
    env.advance(render=not headless)
    step_impacts, slip = read_contact_audio(env)
    impacts.extend(step_impacts)
    peak_pair, peak_pad = force_peaks(env)
    speed = object_speed(env, previous)
    active = activity(ctx, peak_pair, speed, slip)
    times.append(float(ctx.time_s))
    forces.append(peak_pair)
    speeds.append(speed)
    activities.append(active)
    _capture_after_step(
        env,
        capture,
        specs,
        headless=headless,
        record_tactile=record_tactile,
        peak_pair=peak_pair,
        peak_pad=peak_pad,
        speed=speed,
        active=active,
        step=step,
        pc_points=pc_points,
    )
    return False


def _controller_step(controller: Any, ctx: Any) -> bool:
    try:
        controller.step(ctx)
    except (ValueError, RuntimeError) as error:
        if is_divergence(error):
            return True
        raise
    return bool(getattr(controller, "failed", False))


def _capture_after_step(
    env: Any,
    capture: EpisodeCapture,
    specs: dict[str, Any],
    *,
    headless: bool,
    record_tactile: bool,
    peak_pair: float,
    peak_pad: dict[str, float],
    speed: float,
    active: float,
    step: int,
    pc_points: int,
) -> None:
    if headless:
        return
    capture_step(
        env,
        capture,
        read_sensed(env, specs),
        peak_pair=peak_pair,
        peak_pad=peak_pad,
        speed=speed,
        activity=active,
        step=step,
        pc_points=pc_points,
        record_tactile=record_tactile,
    )


def _outcome(
    env: Any,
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
