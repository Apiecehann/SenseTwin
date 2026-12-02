"""Command-line resolution for ``scripts/run_task.py``.

The parser is one long block of help text, kept verbatim from the tool because ``--help`` is a contract a reader and
the tests both read. It lives beside the tool rather than inside it only because the tool's module docstring, its face
and its ``main`` no longer fit around it in one file. The description is the tool's own first docstring line, handed in
by ``main`` rather than read here, because the tool is the file that says what it does.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from sensetwin.envs.controllers import CONTROLLERS
from sensetwin.learning.export import WRITERS, ActionRepresentation, ActionSpace
from sensetwin.sensors.vision.lens import PROJECTION_MODES
from sensetwin.learning.policies import CheckpointMismatch, load_checkpoint
from sensetwin.learning.recording import ENCODING_JPEG, FRAME_ENCODINGS
from sensetwin.sim.config import DEFAULT_PHYSICS_PRESET, PHYSICS_PRESETS
from sensetwin.runtime.diagnostics import DIAGNOSTIC_NAMES
from sensetwin.runtime.trials import TrialError, TrialPlan
from sensetwin.envs.config_file import ConfigFileError, read_task_config
from sensetwin.envs.registry import load_cfg, task_ids
from sensetwin.runtime.runner.run_task_trials import trial_plan_for
from sensetwin.learning.visualization import VIEWER_TYPES
from sensetwin.learning.visualization.video import DEFAULT_VIDEO_ENV

PRIMARY_TASK = "SenseTwin-MoveCup-v0"
from sensetwin.paths import CONFIGS_DIR
DEFAULT_TASK_CONFIG = CONFIGS_DIR / "tasks/move_cup_factory.yaml"


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value




def resolve_arguments(args: argparse.Namespace) -> tuple[str, str, TrialPlan] | int:
    if args.list:
        for task_id in task_ids():
            print(f"  {task_id}")
        return 0
    if args.episodes <= 0:
        print("--episodes must be positive", file=sys.stderr)
        return 3
    if args.chunk_execute_steps is not None and not args.checkpoint:
        print(
            "--chunk-execute-steps configures checkpoint inference and needs "
            "--checkpoint",
            file=sys.stderr,
        )
        return 3
    if args.sensor_config is not None and any(
        value is not None for value in (args.camera_projection, args.camera_fov, args.camera_observe)
    ):
        print(
            "--sensor-config states which of this run's sensors are carried and what each is for — observed, or recorded "
            "only — and the --camera-* flags state the cameras the task defines, or the same roles one at a time; a run "
            "that cannot agree with itself about its cameras is refused rather than ordered",
            file=sys.stderr,
        )
        return 3
    mode = args.mode or ("eval" if args.checkpoint else "smoke")
    controller_name = "model" if args.checkpoint else (args.controller or "zero")
    try:
        # Answerable from the arguments alone, so a success target an evaluation may not have, or numbers that cannot
        # reach each other, cost a message rather than a scene build and half a run.
        trials = trial_plan_for(mode, seed=args.seed, episodes=args.episodes, successes=args.successes)
    except TrialError as exc:
        print(f"[run] {exc}", file=sys.stderr)
        return 3
    return mode, controller_name, trials

def read_checkpoint(args: argparse.Namespace) -> Any:
    # The checkpoint is *read* here and *loaded* after the scene is built. The two are different questions: whether the
    # file is a policy checkpoint is answerable on a CPU in milliseconds, and whether it is a checkpoint for *this*
    # environment needs `env.spec.spec_hash()`. Doing the cheap half early is what keeps a typo in a path from costing a
    # scene build before it is reported.
    checkpoint_payload = None
    if args.checkpoint:
        try:
            checkpoint_payload = load_checkpoint(args.checkpoint)
        except CheckpointMismatch as exc:
            print(f"[run] refusing the checkpoint: {exc}", file=sys.stderr)
            return 3
    return checkpoint_payload

def read_task_sheet(args: argparse.Namespace) -> tuple[Any, Any, str] | int:
    # The config is resolved *first*, because everything below is keyed by the task id and a file that cannot be read
    # should cost a message rather than a run directory. `read_task_config` is the half that needs no simulator, so a
    # broken file is a usage error that returns before any GPU work; `build` is the half that constructs the config,
    # through the class the file's id resolves to, so every derived field follows from the file's own numbers.
    config_file = None
    config_path = args.task_config
    if config_path is None and args.task is None:
        config_path = DEFAULT_TASK_CONFIG
    if config_path is not None:
        try:
            config_file = read_task_config(config_path)
            cfg = config_file.build()
        except ConfigFileError as exc:
            print(f"{exc}", file=sys.stderr)
            return 3
        task_id = config_file.task_id
        print(f"[run] config file {config_file.path} -> {task_id}")
    else:
        task_id = args.task
        cfg = load_cfg(task_id)()  # load_cfg mirrors the gym entry point, so it hands back the class
    return config_file, cfg, task_id
