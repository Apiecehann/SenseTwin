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




def add_camera_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the camera and sensor-file half of a run."""
    # The camera half is stated one way or the other — a sensor file, or the camera flags — and the check is here
    # rather than in an argparse group because the three flags are *not* exclusive with each other: a run re-lenses a
    # view and observes it, and `--camera-fov` says which angle the `--camera-projection` it names is at.
    cameras = parser.add_argument_group("the camera half", "one statement of it: a file, or these three flags")
    # Whether a camera is built at all, which is *not* whether its frames are kept: `--no-video` stores none and still
    # renders every declared view on the step that reads it. Declared as `--camera`/`--no-camera` because
    # `BooleanOptionalAction` *negates the name it is given*: a `--no-camera` declaration would make the flag the
    # negative of `--no-no-camera` and passing it would set the value to False (measured — `--no-camera` alone parsed as
    # `no_camera=False`). So the base name is the positive one and `--no-camera` is the spelling a run passes.
    cameras.add_argument(
        "--camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="build the camera views this task declares, which is what a run does unless --no-camera is written. "
        "--no-camera builds no camera at all: the views are stated and not constructed, so nothing is rendered and no "
        "frame is stored, and the run records where its bodies were instead (`scene/<body>/pose`). That is the "
        "collection half of a two-step collect: the trajectory is the physics, and the pictures are drawn again from the "
        "poses by `scripts/render_video.py`, which makes a render pass on another machine possible. "
        "Stronger than --no-video, which still builds and renders every declared view and only stops storing it",
    )
    cameras.add_argument(
        "--sensor-config",
        default=None,
        metavar="FILE",
        help="YAML file stating the role of each camera this run carries, by the sensor's own name: which of the task's "
        "sensors are built and observed (their frames enter the MDP as an observation group) and which are recorded "
        "only (see sensetwin.sensors.views). The task config defines the sensors and their "
        "params; this states what the run does with them, and a role for a sensor the task does not define is refused. "
        "It is what a collection and an evaluation of one study share, and a field it states that --task-config also "
        "states is refused. Mutually exclusive with the --camera-* flags; what a file does not state keeps the task "
        "config's own",
    )
    cameras.add_argument(
        "--camera-projection",
        action="append",
        default=None,
        metavar="[VIEW=]MODE",
        help="draw a declared view through this projection instead of the one its mount declares; repeat for more, and "
        "write VIEW= to state one camera's lens rather than every camera's (e.g. wrist=fisheye_equidistant). The ray "
        "tracer takes a ray grid rather than a camera, so any of the tier's eight modes renders natively at the same "
        "cost per pixel (sensetwin.sensors.vision.rays): a fisheye here is a fisheye, with rays a pinhole never "
        "sampled. Choices: " + ", ".join(PROJECTION_MODES),
    )
    cameras.add_argument(
        "--camera-fov",
        action="append",
        default=None,
        metavar="[VIEW=]DEG",
        help="state a declared view's lens by its horizontal field of view [deg] instead of by its focal length, which "
        "is solved for it (LensModel.from_fov); VIEW= states it for one camera rather than every one. With "
        "--camera-projection this states the mode and the angle; on its own it re-frames the mount's own projection. A "
        "re-frame draws a new lens and not a recalibrated one, so the mount's distortion is not carried over "
        "(sensetwin.sensors.vision.camera.camera_mounts)",
    )
    cameras.add_argument(
        "--camera-observe",
        action="append",
        default=None,
        metavar="VIEW",
        help="frames of this declared view enter the MDP as an observation group (tasks.spec.CAMERA_GROUP); repeat for "
        "more than one, in the order a model's camera axis should be in. This is what a checkpoint whose model file "
        "names the view reads at run time, and it is off by default: a declared camera is data generation "
        "until a run observes it (sensetwin.sensors.vision.camera)",
    )
    parser.add_argument(
        "--diagnostics",
        action="append",
        default=None,
        metavar="NAME",
        help=f"extra signals to record for later analysis; repeat or comma-separate, or pass 'none'. "
        f"Choices: {', '.join(DIAGNOSTIC_NAMES)}. Default: force for --mode eval, with plan for a checkpoint "
        f"controller and attention when its model supports it; none in other modes. See docs/11-recording §8",
    )


def add_output_arguments(parser: argparse.ArgumentParser) -> None:
    """Add diagnostics, viewer, path listing, and dependency options."""
    parser.add_argument("--print-every", type=int, default=1, help="print progress every N finished episodes")
    parser.add_argument(
        "--view",
        default="none",
        choices=("none", *VIEWER_TYPES),
        help="draw the run with a visualizer: 'viser' serves a browser view, 'rerun' can record an .rrd",
    )
    parser.add_argument("--view-port", type=int, default=None, help="override the viewer's serving port")
    parser.add_argument(
        "--view-envs",
        type=int,
        default=1,
        help="how many environments to draw; a vectorised scene is unreadable and slow when all of them are drawn",
    )
    parser.add_argument("--list", action="store_true", help="list registered task ids and exit")
    parser.add_argument(
        "--deps",
        default="auto",
        choices=("auto", "check", "off"),
        help="what to do about the framework's own dependencies before building anything (Module 01). 'auto' checks "
        "and installs whatever is missing, which is the one command a new machine needs; 'check' reports and changes "
        "nothing; 'off' skips the check entirely. The verdict is recorded in the run directory as deps.json either way",
    )
    parser.add_argument(
        "--deps-strict",
        default=False, action=argparse.BooleanOptionalAction,
        help="treat a dependency *warning* as a failure and refuse the run. What CI wants: this box's own warning "
        "includes the closure pass reporting isaaclab's warp-lang==1.13.0 against the 1.17.0 the Newton move knowingly "
        "overrides, which is real and is not worth stopping a run over by default",
    )
    parser.add_argument(
        "--deps-upgrade",
        default=False, action=argparse.BooleanOptionalAction,
        help="bring every declared package to the newest version its own range allows, rather than only filling gaps",
    )
    parser.add_argument(
        "--deps-vram",
        type=float,
        default=None,
        metavar="MIB",
        help="what this run wants of the device [MiB], for the check's own budget comparison (default: the measured "
        "1.35 GiB + 7 MB per environment, at this run's width)",
    )
    parser.add_argument(
        "--deps-report",
        default=False, action=argparse.BooleanOptionalAction,
        help="print the whole dependency report rather than one line of it",
    )
