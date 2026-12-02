"""The command line of ``tools/run_task.py``: every flag a run takes, and what the arguments resolve to.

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
from sensetwin.sim.runtime.cfg import DEFAULT_PHYSICS_PRESET, PHYSICS_PRESETS
from sensetwin.sim.runtime.diagnostics import DIAGNOSTIC_NAMES
from sensetwin.sim.runtime.trials import TrialError, TrialPlan
from sensetwin.envs.config_file import ConfigFileError, read_task_config
from sensetwin.envs.registry import load_cfg, task_ids
from sensetwin.envs.runner.run_task_trials import trial_plan_for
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


def parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python tools/run_task.py", description=description)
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
        "examples/configs/move-cup.yml (see tasks.config_file). Everything the file does not name keeps the value "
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
        "rebuilt (see runtime.cfg). The 30 Hz control rate is the same in all three, so the resolution is the one knob "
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
        "poses by `tools/replay_render.py`, which is what makes a render pass on another machine possible at all. "
        "Stronger than --no-video, which still builds and renders every declared view and only stops storing it",
    )
    cameras.add_argument(
        "--sensor-config",
        default=None,
        metavar="FILE",
        help="YAML file stating the role of each camera this run carries, by the sensor's own name: which of the task's "
        "sensors are built and observed (their frames enter the MDP as an observation group) and which are recorded "
        "only (see hardware.sensors.views, docs/04-hardware section 8). The task config defines the sensors and their "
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
        "cost per pixel (hardware.sensors.rays): a fisheye here is a fisheye, with rays for angles a pinhole never "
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
        "(hardware.sensors.camera.camera_mounts)",
    )
    cameras.add_argument(
        "--camera-observe",
        action="append",
        default=None,
        metavar="VIEW",
        help="frames of this declared view enter the MDP as an observation group (tasks.spec.CAMERA_GROUP); repeat for "
        "more than one, in the order a model's camera axis should be in. This is what a checkpoint whose model file "
        "names the view reads at run time, and it is off by default: a declared camera is data generation "
        "until a run observes it (hardware.sensors.camera, docs/02-tasks §3.5)",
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
    return parser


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
