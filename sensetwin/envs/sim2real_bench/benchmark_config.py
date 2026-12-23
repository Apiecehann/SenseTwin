"""Configuration vocabulary for native Sim2Real Bench environments."""

from __future__ import annotations

import os
from dataclasses import field

from sensetwin.envs.cfg_manipulation import ManipulationTaskCfg
from sensetwin.envs.sim2real_bench.benchmark_render import BenchmarkRenderCfg
from sensetwin.envs.sim2real_bench.harness import (
    BenchTaskDef,
    resolve_task_camera_with_up,
)
from sensetwin.envs.sim2real_bench.harness_assets import (
    normalize_tactile_type,
    wrist_camera_entry,
)
from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.presets import lab_real2sim_entries
from sensetwin.envs.cfg_sensors import SensorsCfg
from sensetwin.sim.backends import configclass

from .audio_intervals import Intervals, configure


def _batch_normal_forces() -> bool:
    name = "SENSETWIN_BENCH_BATCH_NORMAL_FORCES"
    value = os.environ.get(name, "1")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


@configclass
class BenchmarkEnvCfg(ManipulationTaskCfg):
    """Normal manipulation config plus native Bench episode controls."""

    benchmark_task: BenchTaskDef | None = field(
        default=None, repr=False, compare=False,
    )
    benchmark_contact_work: bool = False
    benchmark_intervals: Intervals | None = None
    benchmark_variant_id: int = 0
    benchmark_tactile_enabled: bool | None = None
    benchmark_tactile_res: int | tuple[int, int] = 128
    benchmark_batch_normal_forces: bool = field(
        default_factory=_batch_normal_forces
    )
    benchmark_render: BenchmarkRenderCfg = field(
        default_factory=BenchmarkRenderCfg
    )


def benchmark_cfg(
    task: BenchTaskDef,
    *,
    num_envs: int = 1,
    variant_id: int = 0,
    camera_profile: str = "auto",
    renderer: str = "ovrtx",
    width: int = 160,
    height: int = 120,
    presentation_width: int = 640,
    presentation_height: int = 480,
    render_mode: str = "PathTracing",
    spp: int = 4,
    samples_per_iteration: int = 4,
    denoise: bool = True,
    tactile_type: str = "gelsight",
    device: str = "cuda:0",
    include_cameras: bool = True,
    include_wrist: bool = True,
    dual_wrist: bool = False,
    tactile_enabled: bool | None = None,
    tactile_res: int | tuple[int, int] = 128,
    intervals: Intervals | None = None,
) -> BenchmarkEnvCfg:
    """Builds the normal task config consumed by evaluation and collection."""
    tactile_kind = normalize_tactile_type(tactile_type)
    cfg = BenchmarkEnvCfg()
    cfg.benchmark_task = task
    cfg.meta.task_id = task.task_id
    cfg.meta.version = "1.0.0"
    cfg.meta.description = task.title_en
    cfg.meta.tags = ("sim2real_bench", task.modality)
    cfg.meta.requires = ("newton.mjwarp",)
    cfg.episode.length_s = float(task.duration_s)
    cfg.episode_length_s = float(task.duration_s)
    cfg.scene.num_envs = max(1, int(num_envs))
    cfg.sim.device = str(device)
    _configure_physics(cfg, task)
    cfg.benchmark_variant_id = int(variant_id)
    cfg.benchmark_tactile_enabled = (
        False if tactile_kind == "none" else tactile_enabled
    )
    cfg.benchmark_tactile_res = _tactile_resolution(tactile_res)
    cfg.benchmark_render = BenchmarkRenderCfg(
        dataset_width=int(width),
        dataset_height=int(height),
        presentation_width=int(presentation_width),
        presentation_height=int(presentation_height),
        render_mode=str(render_mode),
        spp=int(spp),
        samples_per_iteration=int(samples_per_iteration),
        denoise=bool(denoise),
    )
    cfg.robot = _robot_profile(task.robot_mode, tactile_kind)
    cfg.sensors = _sensors(
        task,
        renderer=renderer,
        width=width,
        height=height,
        camera_profile=camera_profile,
        tactile_type=tactile_kind,
        include_cameras=include_cameras,
        include_wrist=include_wrist,
        dual_wrist=dual_wrist,
    )
    if cfg.sensors.pad_entries():
        from sensetwin.sensors.tactile.backends.newton_pad import pad_solver

        cfg.sim.physics = pad_solver(
            cfg.sim.physics,
            coupling=cfg.sensors.pad_coupling,
        )
    _place_receiver(task, cfg.sensors)
    configure(cfg, intervals)
    cfg.sim.render_interval = int(cfg.decimation)
    return cfg


def _place_receiver(task, sensors):
    if getattr(task, "strict_calibration", None) is not None:
        from .audio_preview import place_microphone
        place_microphone(sensors)


def _tactile_resolution(
    value: int | tuple[int, int],
) -> int | tuple[int, int]:
    if isinstance(value, tuple):
        return tuple(max(16, int(v)) for v in value)
    return max(16, int(value))


def _robot_profile(robot_mode: str, tactile_type: str) -> str:
    prefix = (
        "franka_robotiq"
        if robot_mode == "franka_robotiq"
        else "aloha_vx300s"
    )
    if tactile_type == "none":
        return prefix
    return f"{prefix}_{tactile_type}"


def _sensors(
    task: BenchTaskDef,
    *,
    renderer: str,
    width: int,
    height: int,
    tactile_type: str,
    camera_profile: str,
    include_cameras: bool,
    include_wrist: bool,
    dual_wrist: bool,
) -> SensorsCfg:
    strict = getattr(task, "strict_calibration", None) is not None
    audio = strict or task.modality in ("audio", "omni")
    entries = lab_real2sim_entries(
        robot=_robot_profile(task.robot_mode, tactile_type),
        renderer=renderer,
        width=width,
        height=height,
        include_wrist=False,
        include_tactile=False,
        include_audio=audio and not getattr(task, "drive_only", False),
    )
    entries = tuple(
        entry
        for entry in entries
        if entry.kind not in ("camera", "contact")
    )
    camera_entries = (
        _camera_entries(
            task,
            renderer,
            width,
            height,
            camera_profile=camera_profile,
            include_wrist=include_wrist,
            dual_wrist=dual_wrist,
        )
        if include_cameras
        else ()
    )
    entries = camera_entries + entries
    return SensorsCfg(
        entries=entries,
        renderer=renderer,
        modalities=("rgb",),
        record_samples=True,
        force_observe=False,
    )


def _camera_entries(
    task: BenchTaskDef,
    renderer: str,
    width: int,
    height: int,
    *,
    camera_profile: str = "auto",
    include_wrist: bool,
    dual_wrist: bool,
) -> tuple[SensorCfg, ...]:
    eye, lookat, up, fov = resolve_task_camera_with_up(task, camera_profile)
    scene = SensorCfg(
        name="scene",
        kind="camera",
        role="observe",
        renderer=renderer,
        bind="world",
        eye=eye,
        lookat=lookat,
        up=up,
        projection="perspective",
        fov_deg=fov,
        width=int(width),
        height=int(height),
        clipping_range=(0.005, 100.0),
        update_period=0.0,
    )
    if not include_wrist:
        return (scene,)
    return (scene, *_wrist_entries(
        task.robot_mode,
        renderer,
        width,
        height,
        dual=dual_wrist,
    ))


def _wrist_entries(
    robot_mode: str,
    renderer: str,
    width: int,
    height: int,
    *,
    dual: bool,
) -> tuple[SensorCfg, ...]:
    both = dual and robot_mode == "aloha_bimanual"
    sides = ("left", "right") if both else ("left",)
    return tuple(
        wrist_camera_entry(
            f"wrist_{side}" if len(sides) > 1 else "wrist",
            robot_mode, side, renderer, width, height,
        )
        for side in sides
    )


def task_from_cfg(cfg: BenchmarkEnvCfg) -> BenchTaskDef:
    """Keep the caller's scene, controller and material closures together."""
    if cfg.benchmark_task is None:
        raise ValueError("Build the task configuration with benchmark_cfg")
    return cfg.benchmark_task


def _configure_physics(cfg: BenchmarkEnvCfg, task: BenchTaskDef) -> None:
    from . import all_tasks

    # Direct task factories and registry launches use the same locked physics.
    if task.timed_waypoints or task.task_id in all_tasks():
        cfg.decimation = 8
        cfg.sim.dt = 1.0 / 240.0
        cfg.sim.physics.num_substeps = task.physics_substeps
        solver = cfg.sim.physics.solver_cfg
        solver.impratio = 10.0
        solver.iterations = 80
        solver.nconmax = max(solver.nconmax or 0, 2048)
        solver.njmax = max(solver.njmax or 0, 8192)
        cfg.sim.physics.collision_cfg.rigid_contact_max = max(
            cfg.sim.physics.collision_cfg.rigid_contact_max or 0, 4096
        )
