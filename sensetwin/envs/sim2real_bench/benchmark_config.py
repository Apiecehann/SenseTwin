"""Configuration vocabulary for native Sim2Real Bench environments."""

from __future__ import annotations

from dataclasses import field
from typing import Any

from sensetwin.envs.cfg_manipulation import ManipulationTaskCfg
from sensetwin.envs.sim2real_bench.benchmark_render import BenchmarkRenderCfg
from sensetwin.envs.sim2real_bench.harness import (
    BenchTaskDef,
    resolve_task_camera,
)
from sensetwin.envs.sim2real_bench.harness_assets import (
    normalize_tactile_type,
)
from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.presets import lab_real2sim_entries
from sensetwin.envs.cfg_sensors import SensorsCfg
from sensetwin.sim.backends import configclass


@configclass
class BenchmarkEnvCfg(ManipulationTaskCfg):
    """Normal manipulation config plus native Bench episode controls."""

    benchmark_variant_id: int = 0
    benchmark_tactile_enabled: bool | None = None
    benchmark_tactile_res: int = 128
    benchmark_render: BenchmarkRenderCfg = field(
        default_factory=BenchmarkRenderCfg
    )


def benchmark_cfg(
    task: BenchTaskDef,
    *,
    num_envs: int = 1,
    variant_id: int = 0,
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
    tactile_res: int = 128,
) -> BenchmarkEnvCfg:
    """Builds the normal task config consumed by evaluation and collection."""
    tactile_kind = normalize_tactile_type(tactile_type)
    cfg = BenchmarkEnvCfg()
    cfg.meta.task_id = task.task_id
    cfg.meta.version = "1.0.0"
    cfg.meta.description = task.title_en
    cfg.meta.tags = ("sim2real_bench", task.modality)
    cfg.meta.requires = ("newton.mjwarp",)
    cfg.episode.length_s = float(task.duration_s)
    cfg.episode_length_s = float(task.duration_s)
    cfg.scene.num_envs = max(1, int(num_envs))
    cfg.sim.device = str(device)
    cfg.benchmark_variant_id = int(variant_id)
    cfg.benchmark_tactile_enabled = (
        False if tactile_kind == "none" else tactile_enabled
    )
    cfg.benchmark_tactile_res = max(16, int(tactile_res))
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
    cfg.sim.render_interval = int(cfg.decimation)
    return cfg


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
    include_cameras: bool,
    include_wrist: bool,
    dual_wrist: bool,
) -> SensorsCfg:
    tactile = task.modality in ("tactile", "omni")
    audio = task.modality in ("audio", "omni")
    entries = lab_real2sim_entries(
        robot=_robot_profile(task.robot_mode, tactile_type),
        renderer=renderer,
        width=width,
        height=height,
        include_wrist=False,
        include_tactile=False,
        include_audio=audio,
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
    include_wrist: bool,
    dual_wrist: bool,
) -> tuple[SensorCfg, ...]:
    eye, lookat, fov = resolve_task_camera(task)
    scene = SensorCfg(
        name="scene",
        kind="camera",
        role="observe",
        renderer=renderer,
        bind="world",
        eye=eye,
        lookat=lookat,
        up=(0.0, 0.0, 1.0),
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
    if robot_mode == "franka_robotiq":
        return (
            _camera(
                "wrist",
                renderer,
                "Robot/gripper/Geometry/base_mount/base",
                (0.078, 0.0, 0.015),
                (0.0, 0.0, 0.205),
                (-1.0, 0.0, 0.0),
                width,
                height,
            ),
        )
    if not dual:
        return (
            _camera(
                "wrist",
                renderer,
                "RobotLeft/aloha_gripper_link",
                (0.032, 0.0, 0.056),
                (0.190, 0.0, -0.015),
                (0.0, 0.0, 1.0),
                width,
                height,
            ),
        )
    return tuple(
        _camera(
            f"wrist_{side}",
            renderer,
            f"Robot{side.title()}/aloha_gripper_link",
            (0.032, 0.0, 0.056),
            (0.190, 0.0, -0.015),
            (0.0, 0.0, 1.0),
            width,
            height,
        )
        for side in ("left", "right")
    )


def _camera(
    name: str,
    renderer: str,
    bind: str,
    eye: tuple[float, float, float],
    lookat: tuple[float, float, float],
    up: tuple[float, float, float],
    width: int,
    height: int,
) -> SensorCfg:
    return SensorCfg(
        name=name,
        kind="camera",
        role="observe",
        renderer=renderer,
        bind=bind,
        eye=eye,
        lookat=lookat,
        up=up,
        projection="perspective",
        fov_deg=74.0,
        width=int(width),
        height=int(height),
        clipping_range=(0.02, 100.0),
        update_period=0.0,
    )


def task_from_cfg(cfg: Any) -> BenchTaskDef:
    """Looks up the task definition named by a Bench config."""
    from sensetwin.envs.sim2real_bench import all_tasks

    task_id = str(cfg.meta.task_id)
    try:
        return all_tasks()[task_id]
    except KeyError:
        raise KeyError(f"unknown Sim2Real Bench task {task_id!r}") from None
