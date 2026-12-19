"""Build the Bench preview environment, its writer and its sensed specs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sensetwin.envs.sensed import sensed_specs
from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.harness_io import Mp4PipeWriter
from sensetwin.envs.sim2real_bench.observer_product import (
    observer_products,
)

DEFAULT_WIDTH: int = 640
"""The observer camera tile's default width [px]."""

DEFAULT_HEIGHT: int = 480
"""The observer camera tile's default height [px]."""

VIDEO_FILE: str = "video_silent.mp4"
"""The montage the preview writes."""


def build_env(
    task: Any,
    variant_id: int,
    headless: bool,
    tactile_type: str,
    width: int,
    height: int,
    spp: int,
    samples_per_iteration: int,
    render_mode: str,
    denoise: bool,
    camera_profile: str = "auto",
) -> tuple[BenchmarkEnv, Any | None]:
    """Builds the preview environment and its observer product layer.

    Args:
        task: The Bench task definition.
        variant_id: Geometry variant index.
        headless: Whether the preview builds no camera.
        tactile_type: The optical tactile hardware the run carries.
        width: Observer camera width [px].
        height: Observer camera height [px].
        spp: Observer samples per pixel.
        samples_per_iteration: Samples one observer step may consume.
        render_mode: Observer render mode.
        denoise: Whether the observer product denoises.

    Returns:
        The environment and its observer layer, or ``None`` in headless mode.
    """
    cfg = benchmark_cfg(
        task,
        num_envs=1,
        variant_id=int(variant_id),
        width=int(width),
        height=int(height),
        presentation_width=int(width),
        presentation_height=int(height),
        camera_profile=camera_profile,
        render_mode=render_mode,
        spp=int(spp),
        samples_per_iteration=int(samples_per_iteration),
        denoise=bool(denoise),
        tactile_type=tactile_type,
        device="cuda:0",
        include_cameras=not headless,
        include_wrist=True,
        dual_wrist=task.robot_mode == "aloha_bimanual",
    )
    cfg.benchmark_contact_work = bool(task.contact_pairs)
    if not headless and cfg.sensors.audio_observe:
        from .audio_preview import place_microphone
        place_microphone(cfg.sensors)
    env = BenchmarkEnv(cfg)
    if headless:
        return env, None
    return env, observer_products(env, cfg.benchmark_render)


def make_writer(
    output: Path,
    layout: Any,
    headless: bool,
) -> Mp4PipeWriter | None:
    """Creates the montage writer, or ``None`` for a headless preview."""
    if headless or layout is None:
        return None
    return Mp4PipeWriter(
        output / VIDEO_FILE,
        layout.width,
        layout.height,
        fps=30,
    )


def make_sensed_specs(
    env: BenchmarkEnv,
    headless: bool,
) -> dict[str, Any] | None:
    """Returns the camera and depth declarations a preview reads."""
    if headless:
        return None
    return sensed_specs(env, modalities=("rgb", "depth"))


def total_steps(task: Any, max_steps: int | None) -> int:
    """Returns the number of control steps the preview runs."""
    total = int(round(task.duration_s * 30.0))
    if max_steps is None:
        return max(1, total)
    return min(max(1, total), max(1, int(max_steps)))
