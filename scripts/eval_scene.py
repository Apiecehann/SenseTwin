"""Configure the live scene for local checkpoint evaluation."""

from __future__ import annotations

import argparse
from typing import Any, Mapping

__all__ = ["configure_task"]


def configure_task(
    args: argparse.Namespace,
    num_envs: int,
    provenance: Mapping[str, Any] | None = None,
) -> Any:
    """Build the task config and apply its recorded sensor provenance."""
    from sensetwin.envs.registry import load_cfg

    cfg = load_cfg(args.task)()
    if "sim2real_bench" in tuple(cfg.meta.tags):
        cfg = _configure_benchmark(args, cfg, num_envs)
    else:
        cfg = _configure_regular_task(args, cfg, num_envs)
    return _apply_checkpoint_provenance(cfg, provenance)


def _configure_regular_task(
    args: argparse.Namespace,
    cfg: Any,
    num_envs: int,
) -> Any:
    from sensetwin.sensors.presets import lab_real2sim_entries
    from sensetwin.sensors.tactile.backends.newton_pad import (
        PAD_COUPLING_PROXY,
    )

    cfg.scene.num_envs = num_envs
    cfg.sim.render_interval = cfg.decimation
    use_default_scenery = (
        str(args.renderer) == "newton_warp"
        and str(args.scenery) == "lab-real2sim"
    )
    cfg.scenery = "" if use_default_scenery else str(args.scenery)
    cfg.robot = str(args.robot)
    cfg.sensors.renderer = str(args.renderer)
    cfg.sensors.modalities = ("rgb",)
    cfg.sensors.record_samples = True
    cfg.sensors.force_observe = True
    cfg.sensors.depth_profile = str(args.depth_profile)
    cfg.sensors.pad_coupling = PAD_COUPLING_PROXY
    microphones = _evaluation_audio(cfg, args)
    cfg.sensors.entries = lab_real2sim_entries(
        robot=str(args.robot),
        renderer=str(args.renderer),
        width=int(args.width),
        height=int(args.height),
        include_wrist=not args.no_wrist,
        include_second_scene=not args.no_second_scene,
        include_tactile=not getattr(args, "no_tactile", False),
        include_audio=False,
        tactile_renderer="vbts",
        tactile_width=int(args.tactile_width),
        tactile_height=int(args.tactile_height),
        audio_renderer=getattr(args, "audio_renderer", None) or "pbr",
        audio_material=getattr(args, "audio_material", "plastic_hard_2"),
        audio_mechanism=getattr(args, "audio_mechanism", "impact"),
        audio_prompt=getattr(
            args,
            "audio_prompt",
            "A robotic arm manipulates objects on a matte laboratory "
            "workbench.",
        ),
    ) + microphones
    return cfg


def _evaluation_audio(cfg, args):
    if getattr(args, "no_audio", False):
        return ()
    from sensetwin.envs.rigid_audio import eligible
    if not eligible(cfg):
        return ()
    return _task_microphones(cfg)


def _task_microphones(cfg):
    from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
    if cfg.sensors.automatic_contacts is None:
        cfg.sensors.automatic_contacts = AutomaticContactCfg()
    cfg.sensors.automatic_contacts.capture_substeps = True
    return cfg.sensors.audio_entries()


def _benchmark_tactile_type(args: argparse.Namespace) -> str:
    if getattr(args, "no_tactile", False):
        return "none"
    robot = str(args.robot).lower()
    if "gelsight" in robot:
        return "gelsight"
    return _default_pad(robot)


def _default_pad(robot):
    if robot in ("franka_robotiq", "aloha_vx300s"):
        return "none"
    return "xense"


def _configure_benchmark(
    args: argparse.Namespace,
    cfg: Any,
    num_envs: int,
) -> Any:
    from sensetwin.envs.sim2real_bench import all_tasks
    from sensetwin.envs.sim2real_bench.benchmark_config import (
        benchmark_cfg,
    )

    task = all_tasks()[str(cfg.meta.task_id)]
    return benchmark_cfg(
        task,
        num_envs=num_envs,
        renderer=str(args.renderer),
        width=int(args.width),
        height=int(args.height),
        tactile_type=_benchmark_tactile_type(args),
        device=str(args.device),
        include_wrist=not args.no_wrist,
    )


def _apply_checkpoint_provenance(
    cfg: Any,
    provenance: Mapping[str, Any] | None,
) -> Any:
    from sensetwin.sensors.config_snapshot import restore_sensor_config

    source = provenance or {}
    _apply_source_identity(cfg, source)
    statement = source.get("sensor_config")
    if not isinstance(statement, Mapping):
        return cfg
    cfg.sensors = restore_sensor_config(
        statement,
        "checkpoint dataset.source.sensor_config",
    )
    return cfg


def _apply_source_identity(
    cfg: Any,
    source: Mapping[str, Any],
) -> None:
    if source.get("robot"):
        cfg.robot = str(source["robot"])
    if source.get("scenery"):
        cfg.scenery = _effective_scenery(cfg, source)


def _effective_scenery(cfg: Any, source: Mapping[str, Any]) -> str:
    renderer = str(source.get("renderer") or cfg.sensors.renderer)
    scenery = str(source.get("scenery") or "")
    if renderer == "newton_warp":
        return _newton_scenery(scenery)
    return scenery


def _newton_scenery(scenery: str) -> str:
    return "" if scenery == "lab-real2sim" else scenery
