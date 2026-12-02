"""The command line of ``scripts/run_task.py``.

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




def add_task_arguments(parser: argparse.ArgumentParser) -> None:
    """Add task selection, action source, and execution controls."""
    # A task is named one way or the other: an id, or a file that names its own id. Mutually exclusive rather than
    # "the file wins", so that a run cannot be handed two tasks and quietly use one of them.
    named = parser.add_mutually_exclusive_group()
    named.add_argument(
        "--task", default=None,
        help="registered task id; overrides the default factory scene (examples/configs/move-cup-factory.yml)",
    )
    named.add_argument(
        "--task-config",
        default=None,
        metavar="FILE",
        help="YAML file naming the task it configures and the settings to change, e.g. "
        "examples/configs/move-cup.yml (see sensetwin.envs.config_file). Everything the file does not name keeps the value "
        "the task class declares, and a setting the class or the instance overwrites is refused rather than ignored",
    )
    parser.add_argument("--mode", default=None, choices=("smoke", "eval", "collect"), help="what the run is for")
    # A controller is named one way or the other: one of the four hand-written ones, or a checkpoint. Mutually
    # exclusive, because "the model wins" would be a run that reports a controller it did not use.
    action_source = parser.add_mutually_exclusive_group()
    action_source.add_argument(
        "--controller", default=None, choices=CONTROLLERS, help="action source (default: zero)"
    )
    action_source.add_argument(
        "--checkpoint",
        default=None,
        metavar="FILE",
        help="a policy checkpoint written by scripts/train.py; wrapped in a ModelController and used as the "
        "controller. Its recorded task spec hash and observation groups are checked against this run and a mismatch "
        "is refused, because either one loaded silently produces actions of the right shape for the wrong model",
    )
    parser.add_argument(
        "--policy-groups",
        action="append",
        default=None,
        metavar="GROUP",
        help="observation groups to hand the checkpoint; repeat for more than one, in the model's own column order. "
        "Default: the list the checkpoint records, which is what it was trained on",
    )


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Add episode, seed, device, and run-directory controls."""
    parser.add_argument(
        "--chunk-execute-steps",
        type=_positive_int,
        default=None,
        metavar="N",
        help="execute N actions from each M-step checkpoint prediction before "
        "replanning (default: ceil(M / 2); N=M is complete open-loop); valid "
        "only with --checkpoint",
    )
    parser.add_argument("--num-envs", type=int, default=4, help="vectorised environments, i.e. trials in flight at once")
    parser.add_argument(
        "--episodes",
        type=int,
        default=2,
        help="trials to run before stopping, in every mode: '--episodes 100' is a hundred rounds on seeds S..S+99, one "
        "seed each, and the run's episodes are its trials. '--mode collect' can also stop early on successes "
        "(--successes); without one it runs all of these trials and keeps the successful ones, which is what a wave of "
        "64 environments with '--export-successful-only' has always done (runtime.trials)",
    )
    parser.add_argument(
        "--successes",
        type=int,
        default=None,
        metavar="N",
        help="stop a collection as soon as N episodes have succeeded, which is what 'collect fifty demonstrations' "
        "means: '--mode collect --successes 50 --episodes 200' is fifty demonstrations out of at most two hundred "
        "attempts, and the run's summary says how many trials they took and which seeds they were. Without it a "
        "collection runs every trial it was given and keeps the successful ones, which is what a wave of 64 "
        "environments with '--export-successful-only' already did. An evaluation may not be given one: its width is its "
        "number of seeds, so stopping a hundred rounds after seventy successes would make its rate a different number",
    )
    parser.add_argument("--max-steps", type=int, default=2000, help="hard cap on environment steps")
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="seed of the run's first trial, and of the controller: trial i is seeded S + i, so a run's trials are the "
        "layouts of S, S+1, S+2, ... and the same trial number is the same layout in every run that reaches it",
    )
    parser.add_argument("--device", default="cuda:0", help="device the simulation runs on")
    parser.add_argument(
        "--physics-preset",
        default=DEFAULT_PHYSICS_PRESET,
        choices=sorted(PHYSICS_PRESETS),
        help="named resolution of the simulation: how finely the integrator steps and how often the contact manifold is "
        "rebuilt (see sim.config). The 30 Hz control rate is the same in all three, so the resolution is the one knob "
        "that moves; a task may refuse one (the cube-in-plate family refuses the 166.7 us step).",
    )
    parser.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="let the physics manager capture its step in a CUDA graph. On by default, because it is what the task "
        "config ships, what the evaluation tier runs, and what every diagnostic now measures; --no-cuda-graph is the "
        "eager path and is a *different physical realisation*, not a slower copy of the same one",
    )
    parser.add_argument("--run-root", default="runs", help="parent directory for run directories")
    parser.add_argument("--tag", default="", help="label appended to the run directory name")


def add_export_a_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the primary dataset export options."""
    parser.add_argument(
        "--export",
        action="append",
        default=None,
        choices=sorted(WRITERS),
        help="write the recorded episodes as a dataset in this file format; repeat for more than one. Each "
        "(space, representation, format) combination lands in its own directory under <run>/datasets/. Default: "
        "nothing is exported, or whatever --export-config states",
    )
    parser.add_argument(
        "--export-config",
        default=None,
        metavar="FILE",
        help="a file stating the export half of this run in one place: the formats, the spaces, the representations, "
        "the chunk and the observation groups (see export.config). A field it names may not also be given as a flag — "
        "one setting has one home — and a field it leaves out is the tool's default",
    )
    parser.add_argument(
        "--export-space",
        action="append",
        default=None,
        choices=[str(space) for space in ActionSpace],
        help=f"coordinate space to export; repeat for more than one (default: {ActionSpace.JOINT})",
    )
    parser.add_argument(
        "--export-representation",
        action="append",
        default=None,
        choices=[str(rep) for rep in ActionRepresentation],
        help=f"action representation to export; repeat for more than one (default: {ActionRepresentation.ABSOLUTE})",
    )
    parser.add_argument(
        "--export-chunk",
        type=int,
        default=None,
        help="chunk length the relative representation anchors on [control steps]; ignored by the other two",
    )


def add_export_b_arguments(parser: argparse.ArgumentParser) -> None:
    """Add export selection and video retention options."""
    parser.add_argument(
        "--export-successful-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="build the dataset out of only the episodes whose task predicate latched. A demonstration that missed the "
        "goal shows a model how to miss it, so a training set is usually the successful half of a wave; the dataset's "
        "manifest records how many of the recording's episodes it kept, and the failed ones stay in the recording",
    )
    parser.add_argument(
        "--export-limit",
        type=int,
        default=None,
        metavar="N",
        help="keep at most the first N of the selected episodes, in the order they closed. With "
        "--export-successful-only this is 'the first N demonstrations that solved it', which is what makes a training "
        "set of an exact size comparable to another one",
    )
    parser.add_argument(
        "--video",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="keep what the task's cameras see in the run's recording: one frame per declared view per control step. "
        "Default: on for --mode collect and --mode eval, where the frames are the point, and off for --mode smoke. "
        "--no-video records the run without them; --video on a task that declares no camera view is refused",
    )
    parser.add_argument(
        "--video-env",
        default=str(DEFAULT_VIDEO_ENV),
        metavar="N",
        help=f"which environment's frames the recording keeps, or 'all' for every world's (default: "
        f"{DEFAULT_VIDEO_ENV}). A camera renders every environment whether or not it is written, so this chooses the "
        f"world in the recording and not the work it costs — except that 'all' writes one entity per world, which is "
        f"what a dataset needs to give every episode of a wave a video, and costs one encode per world per step",
    )
    parser.add_argument(
        "--video-encoding",
        default=ENCODING_JPEG,
        choices=FRAME_ENCODINGS,
        help=f"how the recording stores its colour frames (default: {ENCODING_JPEG}). '{ENCODING_JPEG}' encodes each "
        f"frame and costs 25.7 kB/step over a 480x270 view; '{FRAME_ENCODINGS[1]}' keeps the renderer's own bytes at "
        f"391.1 kB/step, which is what to use when the recording is an analysis' input rather than something to watch. "
        f"See docs/11-recording §4",
    )
