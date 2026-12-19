"""Scripted preview execution over the native Bench environment."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from .harness_profile import capture_profile, stage
from sensetwin.envs.sim2real_bench.benchmark_render import (
    render_metadata,
)
from sensetwin.envs.sim2real_bench.harness_assets import (
    OUT_ROOT,
    normalize_tactile_type,
)
from sensetwin.envs.sim2real_bench.harness_env import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    build_env,
)
from sensetwin.envs.sim2real_bench.harness_observer import (
    observer_layout,
)
from sensetwin.envs.sim2real_bench.harness_run import (
    execute_preview,
    write_presentation,
)
from sensetwin.envs.sim2real_bench.harness_state import report


def run_preview(
    task: Any,
    *,
    out_root: Path = OUT_ROOT,
    out_dir: Path | None = None,
    headless: bool = False,
    variant_id: int = 0,
    seed: int | None = None,
    tactile_type: str = "xense",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    spp: int = 4,
    samples_per_iteration: int = 4,
    render_mode: str = "PathTracing",
    denoise: bool = True,
    camera_profile: str = "auto",
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Runs one scripted demonstration and writes its report and montage."""
    tactile_kind = normalize_tactile_type(tactile_type)
    started = time.monotonic()
    output = out_dir or (out_root / task.task_id)
    output.mkdir(parents=True, exist_ok=True)
    with capture_profile(output):
        with stage("startup"):
            env, observer = build_env(
                task,
                variant_id,
                headless,
                tactile_kind,
                width,
                height,
                spp,
                samples_per_iteration,
                render_mode,
                denoise,
                camera_profile,
            )
        layout = (
            None if headless else observer_layout(env, width, height)
        )
        try:
            result = execute_preview(
                env,
                task,
                output=output,
                headless=headless,
                seed=_episode_seed(task, seed),
                tactile_type=tactile_kind,
                observer=observer,
                layout=layout,
                max_steps=max_steps,
            )
        finally:
            with stage("shutdown"):
                env.close()
    document = report(task, result, tactile_type=tactile_kind)
    document["render"] = render_metadata(
        env.cfg,
        tactile_type=tactile_kind,
    )
    document["elapsed_s"] = round(time.monotonic() - started, 2)
    (output / "metrics.json").write_text(
        json.dumps(document, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if not headless:
        write_presentation(
            output,
            task,
            env,
            layout,
            observer,
            result["state"],
            document,
        )
    _print_report(task, headless, tactile_kind, document)
    return document


def _episode_seed(task, seed):
    return task.default_episode_seed if seed is None else seed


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
