"""Public Sim2Real Bench definitions and preview entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sensetwin.envs.sim2real_bench.harness_assets import (
    OUT_ROOT,
    BenchTaskDef,
    TaskAudioMeta,
    hide_sensor_guides,
    make_aloha_cfg,
    make_franka_robotiq_cfg,
    make_ovrtx_camera,
    make_wrist_ovrtx_camera,
)
from sensetwin.envs.sim2real_bench.harness_force import (
    build_per_pad_force_monitors,
)
from sensetwin.envs.sim2real_bench.harness_io import (
    Mp4PipeWriter,
    resolve_task_camera,
    resolve_task_camera_with_up,
)


def run_benchmark_task(
    task: BenchTaskDef,
    *,
    out_root: Path = OUT_ROOT,
    out_dir: Path | None = None,
    headless: bool = False,
    variant_id: int = 0,
    seed: int | None = None,
    tactile_type: str = "xense",
    width: int = 640,
    height: int = 480,
    spp: int = 4,
    samples_per_iteration: int = 4,
    render_mode: str = "PathTracing",
    denoise: bool = True,
    camera_profile: str = "auto",
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Runs one scripted preview on the native Bench environment."""
    from sensetwin.envs.sim2real_bench.harness_preview import (
        run_preview,
    )

    return run_preview(
        task,
        out_root=out_root,
        out_dir=out_dir,
        headless=headless,
        variant_id=variant_id,
        seed=seed,
        tactile_type=tactile_type,
        width=width,
        height=height,
        spp=spp,
        samples_per_iteration=samples_per_iteration,
        render_mode=render_mode,
        denoise=denoise,
        camera_profile=camera_profile,
        max_steps=max_steps,
    )
