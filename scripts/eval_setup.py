"""Builds the environment, model, and controller for evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from scripts.eval_provenance import (
    evaluation_checkpoint,
    validate_checkpoint_task,
)
from scripts.eval_scene import (
    _configure_regular_task,  # noqa: F401 - legacy test/import shim
    configure_task,
)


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
        load_env,
        register_all,
    )

    register_all()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    num_envs = max(1, min(int(args.num_envs), int(args.episodes)))
    payload, provenance = evaluation_checkpoint(args)
    validate_checkpoint_task(str(args.task), provenance)
    cfg = configure_task(args, num_envs, provenance)
    env = load_env(args.task)(cfg=cfg)
    try:
        model, controller, prediction, execution = _load_policy(
            env,
            args,
            payload,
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


def _load_policy(
    env: Any,
    args: argparse.Namespace,
    payload: Mapping[str, Any] | None = None,
) -> tuple[Any, Any, int, int]:
    from sensetwin.learning.policies import (
        ModelController,
        Pi05Policy,
        default_execute_steps,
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
        payload,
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
    payload: Mapping[str, Any] | None,
) -> Any:
    if args.policy_config is None:
        from sensetwin.learning.policies.checkpoint import (
            load_policy_from_payload,
        )

        if payload is None:
            payload, _ = evaluation_checkpoint(args)
        assert payload is not None
        return load_policy_from_payload(
            payload,
            device=str(args.device),
            spec_hash=env.spec.spec_hash(),
            cameras=cameras,
        )
    return _load_remote_policy(
        env,
        args,
        cameras,
        policy_type,
        read_remote,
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
    from scripts.eval_policy_contract import validate_remote_policy

    validate_remote_policy(env, config, cameras)
    return policy_type(config, device=str(args.device))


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
