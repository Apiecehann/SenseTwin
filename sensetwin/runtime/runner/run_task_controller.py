"""The loop: build the scene, load the action source, open the recording and step until the trials are done.

This is the part of the tool that is a run rather than a decision about one — the environment is built here, the
controller (or the checkpoint's policy) is wrapped here, and the wave loop below is the whole of what a run does per
step. It sits beside the tool because the tool's ``main`` keeps the sequence of its stages and calls each one.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from sensetwin.envs.controllers import build_controller, resets_per_environment
from sensetwin.sensors.kinds import sensor_kind
from sensetwin.runtime.runlog import EpisodeRecord, MetricsRecorder, RunDir
from sensetwin.learning.policies import (
    CheckpointMismatch,
    ModelController,
    default_execute_steps,
    load_policy,
)
from sensetwin.learning.recording import RunRecorder
from sensetwin.runtime.diagnostics import Diagnostics
from sensetwin.runtime.trials import TrialPlan
from sensetwin.envs.registry import load_env
from sensetwin.runtime.runner.run_task_trials import open_trials, trial_line




def open_controller(
    controller_name: str,
    args: argparse.Namespace,
    env: Any,
    run: RunDir,
    checkpoint_payload: Any,
) -> Any:
    if args.checkpoint:
        controller = _checkpoint_controller(args, env, run, checkpoint_payload)
        if isinstance(controller, int):
            return controller
    else:
        controller = build_controller(controller_name, args.seed)
    controller.reset()
    return controller


def _checkpoint_controller(
    args: argparse.Namespace,
    env: Any,
    run: RunDir,
    checkpoint_payload: Any,
) -> Any:
    # The environment is loaded first because its spec hash and observed
    # camera group are part of checkpoint validation. The model may select a
    # subset of those cameras by name.
    observed = env.spec.observations.camera()
    try:
        model = load_policy(
            args.checkpoint,
            device=args.device,
            spec_hash=env.spec.spec_hash(),
            groups=args.policy_groups or None,
            cameras=() if observed is None else tuple(observed.terms),
        )
    except CheckpointMismatch as exc:
        run.close({"error": str(exc)})
        print(f"[run] refusing the checkpoint: {exc}", file=sys.stderr)
        return 3
    refusal = _chunk_refusal(args, model, run)
    if refusal is not None:
        return refusal
    controller = ModelController(
        model,
        groups=model.groups,
        execute_steps=args.chunk_execute_steps,
    )
    execution_steps = _execution_steps(args, model)
    _write_policy_identity(
        args,
        model,
        controller,
        run,
        checkpoint_payload or {},
        execution_steps,
    )
    _print_policy(args, model, observed, execution_steps, checkpoint_payload or {})
    return controller


def _chunk_refusal(args, model, run) -> int | None:
    if args.chunk_execute_steps is None:
        return None
    if args.chunk_execute_steps <= int(model.chunk_size):
        return None
    message = (
        f"--chunk-execute-steps {args.chunk_execute_steps} exceeds "
        f"the model chunk {model.chunk_size}"
    )
    run.close({"error": message})
    print(f"[run] refusing the checkpoint: {message}", file=sys.stderr)
    return 3


def _execution_steps(args, model) -> int:
    if args.chunk_execute_steps is not None:
        return int(args.chunk_execute_steps)
    return int(default_execute_steps(int(model.chunk_size)))


def _write_policy_identity(
    args: argparse.Namespace,
    model: Any,
    controller: Any,
    run: RunDir,
    payload: dict[str, Any],
    execution_steps: int,
) -> None:
    run.write_json(
        "policy.json",
        {
            "checkpoint": str(args.checkpoint),
            "model": payload.get("model"),
            "config": payload.get("config"),
            "identity": payload.get("identity"),
            "groups": list(model.groups),
            "observation_names": list(model.observation_names),
            "action_names": list(model.action_names),
            "chunk_execution": {
                "policy": controller.execution_policy,
                "prediction_steps": int(model.chunk_size),
                "execution_steps": execution_steps,
                "uses_default_execute_steps": (
                    args.chunk_execute_steps is None
                ),
            },
            "dataset": payload.get("dataset"),
            "training": payload.get("training"),
        },
    )


def _print_policy(
    args: argparse.Namespace,
    model: Any,
    observed: Any,
    execution_steps: int,
    payload: dict[str, Any],
) -> None:
    training = payload.get("training") or {}
    camera_note = _camera_note(model, observed)
    print(
        f"[run] policy {args.checkpoint}: "
        f"{model.config.observation_dim} observation channels from "
        f"{list(model.groups)}, chunk {int(model.chunk_size)}, "
        f"execute {execution_steps}, {payload.get('model')} "
        f"trained to epoch {training.get('best_epoch', '?')} "
        f"(best validation loss {training.get('best_validation_loss', '?')})"
        f"{camera_note}"
    )


def _camera_note(model: Any, observed: Any) -> str:
    if not model.cameras:
        return ""
    note = f", reading frames of {list(model.cameras)}"
    if observed is not None and len(observed.terms) > len(model.cameras):
        note += f" out of the {len(observed.terms)} this run observes"
    return note
