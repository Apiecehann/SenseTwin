"""Builds the environment, model, and controller for evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class EvaluationSetup:
    """Immutable runtime collaborators for closed-loop evaluation."""

    args: argparse.Namespace
    out_dir: Path
    cfg: Any
    env: Any
    model: Any
    controller: Any
    prediction_steps: int
    execution_steps: int
    fps: float
    source: str


def prepare_evaluation(args: argparse.Namespace) -> EvaluationSetup:
    """Loads the selected scene and checkpoint."""
    from sensetwin.envs.registry import (
        load_cfg,
        load_env,
        register_all,
    )

    register_all()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    num_envs = max(1, min(int(args.num_envs), int(args.episodes)))
    cfg = _configure_task(args, num_envs)
    env = load_env(args.task)(cfg=cfg)
    try:
        model, controller, prediction, execution = _load_policy(
            env,
            args,
        )
    except Exception:
        env.close()
        raise
    fps = float(
        round(1.0 / (float(cfg.sim.dt) * float(cfg.decimation)), 3)
    )
    print(
        f"[sensetwin.eval] Loaded {source_label(args)} | "
        f"groups={list(model.groups)} | "
        f"sensors={list(model.sensors.encoder_summary())} | "
        f"num_envs={num_envs} trials={args.episodes}",
        flush=True,
    )
    return EvaluationSetup(
        args=args,
        out_dir=out_dir,
        cfg=cfg,
        env=env,
        model=model,
        controller=controller,
        prediction_steps=prediction,
        execution_steps=execution,
        fps=fps,
        source=source_label(args),
    )


def _configure_task(
    args: argparse.Namespace,
    num_envs: int,
) -> Any:
    from sensetwin.envs.registry import load_cfg

    cfg = load_cfg(args.task)()
    if "sim2real_bench" in tuple(cfg.meta.tags):
        return _configure_benchmark(args, cfg, num_envs)
    from sensetwin.sensors.presets import lab_real2sim_entries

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
    cfg.sensors.pad_coupling = "coupled"
    cfg.sensors.entries = lab_real2sim_entries(
        robot=str(args.robot),
        renderer=str(args.renderer),
        width=int(args.width),
        height=int(args.height),
        include_wrist=not args.no_wrist,
        include_second_scene=not args.no_second_scene,
        include_tactile=True,
        include_audio=True,
        tactile_renderer="vbts",
        tactile_width=int(args.tactile_width),
        tactile_height=int(args.tactile_height),
    )
    return cfg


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
        tactile_type="gelsight" if "gelsight" in str(args.robot) else "xense",
        device=str(args.device),
        include_wrist=not args.no_wrist,
    )


def _load_policy(
    env: Any,
    args: argparse.Namespace,
) -> tuple[Any, Any, int, int]:
    from sensetwin.learning.policies import (
        ModelController,
        Pi05Policy,
        default_execute_steps,
        load_policy,
        read_pi05_config,
    )

    observed_camera = env.spec.observations.camera()
    cameras = (
        ()
        if observed_camera is None
        else tuple(observed_camera.terms)
    )
    model = _build_policy(
        env,
        args,
        cameras,
        Pi05Policy,
        read_pi05_config,
        load_policy,
    )
    controller = _build_controller(
        args,
        model,
        ModelController,
    )
    prediction = int(model.chunk_size)
    execution = _execution_steps(
        args,
        prediction,
        default_execute_steps,
    )
    return model, controller, prediction, execution


def _build_policy(
    env: Any,
    args: argparse.Namespace,
    cameras: tuple[str, ...],
    policy_type: Any,
    read_remote: Any,
    read_local: Any,
) -> Any:
    if args.policy_config is None:
        return _load_local_policy(
            env,
            args,
            cameras,
            read_local,
        )
    return _load_remote_policy(
        env,
        args,
        cameras,
        policy_type,
        read_remote,
    )


def _load_local_policy(
    env: Any,
    args: argparse.Namespace,
    cameras: tuple[str, ...],
    read_local: Any,
) -> Any:
    return read_local(
        str(args.checkpoint),
        device=str(args.device),
        spec_hash=env.spec.spec_hash(),
        cameras=cameras,
    )


def _load_remote_policy(
    env: Any,
    args: argparse.Namespace,
    cameras: tuple[str, ...],
    policy_type: Any,
    read_remote: Any,
) -> Any:
    config = read_remote(
        args.policy_config,
        prompt=args.prompt,
        host=args.openpi_host,
        port=args.openpi_port,
    )
    _validate_remote(env, config, cameras)
    return policy_type(config, device=str(args.device))


def _validate_remote(
    env: Any,
    config: Any,
    cameras: tuple[str, ...],
) -> None:
    missing = [name for name in config.cameras if name not in cameras]
    if missing:
        raise ValueError(
            f"Pi0.5 reads cameras {list(config.cameras)} and this "
            f"run observes {list(cameras)}; missing {missing}"
        )
    if int(config.action_dim) != int(env.action_manager.total_action_dim):
        raise ValueError(
            f"Pi0.5 action_dim={config.action_dim} and the task "
            f"has {env.action_manager.total_action_dim} channels"
        )


def _build_controller(
    args: argparse.Namespace,
    model: Any,
    controller_type: Any,
) -> Any:
    try:
        _validate_chunk(args, model)
        return controller_type(
            model,
            groups=model.groups,
            execute_steps=args.chunk_execute_steps,
        )
    except Exception:
        _close_model(model)
        raise


def _execution_steps(
    args: argparse.Namespace,
    prediction: int,
    default_steps: Any,
) -> int:
    if args.chunk_execute_steps is not None:
        return int(args.chunk_execute_steps)
    return int(default_steps(prediction))


def _close_model(model: Any) -> None:
    close = getattr(model, "close", None)
    if callable(close):
        close()


def source_label(args: argparse.Namespace) -> str:
    """Returns the configured checkpoint or remote policy source."""
    source = (
        args.policy_config
        if args.policy_config is not None
        else args.checkpoint
    )
    return Path(source).name


def _validate_chunk(
    args: argparse.Namespace,
    model: Any,
) -> None:
    if (
        args.chunk_execute_steps is None
        or args.chunk_execute_steps <= int(model.chunk_size)
    ):
        return
    raise ValueError(
        f"--chunk-execute-steps {args.chunk_execute_steps} exceeds "
        f"the model chunk {model.chunk_size}"
    )
