"""The camera render: does each declared view produce a frame of the scene its mount points at?

The question is not "does a camera return an image" -- a camera whose rays hit nothing returns an image, and it is
exactly the renderer's clear colour, which is the *constant frame* this project recorded once and read as a broken
renderer. It is "is this the scene, from where the mount says it is", and that is four measurements per view, each of
which fails differently:

* **the sensor's pose against the mount's own numbers** -- millimetres and milliradians. The mount is placed by the
  live body pose and the sensor's pose comes back through the renderer's own site view, so this compares two
  independent placements of the same camera: a prim spawned in the wrong frame (beside the robot rather than under the
  hand) sits at the environment origin, and a camera whose pose is read once instead of every frame stands wherever
  the hand was when the sensor initialized.
* **the share of pixels that are exactly the clear colour** -- 1.0 means every ray missed, which is what "the camera
  works and draws nothing" looks like. It is *not* zero for a correct camera either: the scene camera sees the room's
  open side, and that is background.
* **distinct colours** -- a flat image has one or two; a shaded scene of table, robot and objects has hundreds.
* **the depth at the image centre, per phase of the scripted cycle** -- the one number the mount fixes in advance. The
  wrist camera sits 50 mm behind the finger midpoint and the grasped object is on that axis, so the centre ray's first
  hit is the object's near face at a distance the geometry predicts without the renderer's help.
* **the depth picture, one per view** -- every plane the sweep read, written as a grey mp4 beside the colour video, near
  white and far black, on the range that view measured over the sweep. A depth plane is a value per pixel that a codec
  destroys, so this is a picture of one rather than a record of one: what it is for is a person checking that the depth
  half works at all -- structure, the object nearer than the table, a ray that misses, and the black a lens has no ray
  for. The metres stay in `camera.json`.

Writes one video per view plus stills, so the numbers can be checked against something a person can watch.

**What the scene looks like comes from a config file, not from this tool.** ``--task-config`` hands the build the same
file ``tools/run_task.py`` reads, so the light rig, the per-object paint, the maps and the sky a still was drawn under
are the ones a collection would be drawn under (``docs/02-tasks`` §10) — which is what makes this tool the way to *look
at* an appearance statement. **The cameras come from that file too**: a camera is an entry in the config's sensor block
(``docs/02-tasks`` §13) and this tier carries none of its own, so ``--views`` names cameras the config declares and a
name it does not carry is refused with the ones it does. With no ``--task-config`` the move-cup play config is built,
which declares no sensor at all — so a run of this tool that means to render something passes the sheet that states the
measured pair (``examples/configs/move-cup.yml``).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deps import camera_world_from_opengl  # noqa: E402
from hardware.sensors.camera import (  # noqa: E402
    ROBOT_PRIM_NAME,
    bind_segments,
    frames_from_sensor,
)
from logger.run import RunDir, RunInfo  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.config_file import ConfigFileError, read_task_config  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

# What lives where. This file is the tool's face: ``parse`` and ``main`` keep the stages of a run in their order, and
# the two siblings beside it hold the work by subject -- ``tools.diag_camera_measure`` the mount a view is measured
# against and the failure predicate, ``tools.diag_camera_pictures`` the depth pictures, the videos and the printed
# report. Every name that was importable from here before the split still is: the tool's own imports are kept, and
# everything that moved is re-exported below.
from tools.diag_camera_measure import (  # noqa: E402
    CLEAR_COLOUR,
    POSE_TOLERANCE_MRAD,
    POSE_TOLERANCE_MM,
    TRACKING_TOLERANCE_MM,
    CameraRenderError,
    _angle,
    _failures,
    _frames,
    _quat_matrix,
    expected_pose,
    expected_world_rotation,
    measure,
)
from tools.diag_camera_pictures import (  # noqa: E402
    _by_phase,
    _changing,
    _depth_videos,
    _report,
    _videos,
    depth_picture,
    depth_range,
)


__all__ = [
    "CameraRenderError",
    "depth_picture",
    "depth_range",
    "expected_pose",
    "expected_world_rotation",
    "main",
    "measure",
]


EXIT_RENDER_FAILED = 3
"""Exit code for a view that renders nothing, or renders a scene its mount does not describe."""


def parse() -> argparse.Namespace:
    """Returns the parsed command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--views",
        default=None,
        help="comma-separated cameras of the task config to build and render; the default is every camera its sensor "
        "block declares, in panel order. A name the config does not declare is refused with the ones it does, because "
        "this tier carries no camera of its own: the cameras are entries of the config's `sensors:` block "
        "(examples/configs/move-cup.yml states the measured pair)",
    )
    parser.add_argument(
        "--task-config",
        default=None,
        help="a task config file the scene is built from, the way tools/run_task.py reads one — its `sensors:` block "
        "is where the cameras are, and --views selects among them; the task without it is the move-cup play config, "
        "which declares no camera at all",
    )
    parser.add_argument("--envs", type=int, default=1, help="environments to run")
    parser.add_argument("--controller", choices=("scripted", "zero"), default="scripted")
    parser.add_argument("--steps", type=int, default=660, help="control steps to run (the task's horizon is 660)")
    parser.add_argument("--every", type=int, default=1, help="render and save every n-th control step")
    parser.add_argument("--fps", type=int, default=30, help="video frame rate; the recording's is the control rate")
    parser.add_argument("--stills", type=int, default=4, help="stills to write per view")
    parser.add_argument(
        "--video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write a video per view (the default); --no-video writes the stills only",
    )
    parser.add_argument(
        "--depth-video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write a depth picture per view beside the colour video (the default), on the range that view measured; "
        "--no-depth-video stops keeping the planes, which is what a run of many steps would do to save the memory",
    )
    parser.add_argument(
        "--cost-steps",
        type=int,
        default=20,
        help="control steps to time with no frame read, to price the tier against a camera-less run",
    )
    parser.add_argument("--run-root", default="runs", help="parent directory for the run directory")
    parser.add_argument("--tag", default="", help="label appended to the run directory's name")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    """Renders every named view through a scripted cycle and reports what came back."""
    args = parse()
    # An empty `--views` is a usage error before anything is built, and it is the one case answerable from the arguments
    # alone: the flag was written and said nothing, so there is no camera to render whatever the config declares.
    named = None if args.views is None else tuple(v for v in args.views.split(",") if v)
    if named is not None and not named:
        print(
            "--views was given an empty list, so there is no camera to render; leave it out to render every camera the "
            "task config declares, or name one of them",
            file=sys.stderr,
        )
        return 2
    if args.every < 1:
        print("--every must be at least 1", file=sys.stderr)
        return 2

    # The config is resolved before anything is built, so a file that cannot be read costs a message rather than a scene
    # build — the same order `tools/run_task.py` reads its own in.
    if args.task_config is not None:
        try:
            config_file = read_task_config(args.task_config)
            cfg = config_file.build()
        except ConfigFileError as exc:
            print(f"{exc}", file=sys.stderr)
            return 3
        print(f"[camera] config file {config_file.path} -> {config_file.task_id}")
    else:
        cfg = MoveCupPlayCfg()
    # The views are a *selection* among the cameras the config declares, and not a statement of their mounts: a camera
    # is an entry of the config's sensor block, stating its own bind, placement, lens and resolution
    # (`docs/02-tasks` §13), and this tier carries none of its own to fall back on. So a name the config does not carry
    # is refused here, with the cameras it does, rather than resolved from numbers nobody stated.
    declared = tuple(cfg.sensors.views)
    views = declared if named is None else named
    if not views:
        print(
            f"{'(no --task-config)' if args.task_config is None else args.task_config} declares no camera and none was "
            f"named, so there is no frame to render; pass --task-config with a sheet whose `sensors:` block declares "
            f"cameras (examples/configs/move-cup.yml states the measured pair), or name one with --views",
            file=sys.stderr,
        )
        return 2
    unknown = [view for view in views if view not in declared]
    if unknown:
        print(
            f"--views names {unknown}, which this config does not declare; its cameras are {list(declared) or 'none'}. "
            f"A camera is an entry of the task config's `sensors:` block (`docs/02-tasks` §13), so name one of those "
            f"or state the camera in the sheet",
            file=sys.stderr,
        )
        return 2
    # The arm is the task's (`tasks.cfg.robot_high_pd`), so a scripted run and a rendered one are the same plant: the
    # phases the expert reaches are what the wrist view's centre-depth trace is checked against.
    InstanceCfg(num_envs=args.envs, seed=args.seed).apply(cfg)

    run = RunDir(
        args.run_root,
        RunInfo(
            task_id=cfg.meta.task_id,
            mode="camera",
            seed=args.seed,
            num_envs=args.envs,
            tag=args.tag,
            extra={"views": list(views), "controller": args.controller, "steps": args.steps},
        ),
    )
    print(f"[camera] run {run.path}")

    env = MoveCupEnv(cfg)
    robot = env.scene["robot"]
    body_names = list(robot.data.body_names)
    controller = _controller(args.controller, env)

    frames: dict[str, list[np.ndarray]] = {name: [] for name in views}
    # The depth planes are kept only for the picture: a plane is 4 bytes per pixel per frame, and the numbers the tool
    # *measures* are taken from the frame in hand rather than from the recording. `--no-depth-video` is the way out.
    depths: dict[str, list[np.ndarray]] = {name: [] for name in views}
    traces: dict[str, list[tuple[int, str, float]]] = {name: [] for name in views}
    stills = {name: 0 for name in views}
    # The mounts the config's own entries resolve to, so a frame is measured against the camera it was drawn from: the
    # entry states the bind, the placement and the lens, and a run that re-lensed or *moved* a view would otherwise be
    # reported as a camera in the wrong place.
    mounts = {resolved.name: resolved for resolved in cfg.sensors.resolved_mounts()}
    at_rest = {
        name: measure(name, env.scene[f"camera_{name}"], env, robot, body_names, mounts[name]) for name in views
    }
    print(f"[camera] at rest: " + "  ".join(
        f"{name} {at_rest[name]['position_error_mm']:.3f} mm / "
        f"{at_rest[name]['orientation_error_mrad']:.3f} mrad" for name in views))
    latest = dict(at_rest)
    tracking = {name: at_rest[name]["position_error_mm"] for name in views}
    render_seconds = 0.0
    started = time.perf_counter()
    step = 0
    try:
        for step in range(args.steps):
            env.step(controller.act(env) if controller is not None else _hold(env))
            if step % args.every:
                continue
            rendered = len(frames[views[0]])
            for name in views:
                sensor = env.scene[f"camera_{name}"]
                read_started = time.perf_counter()
                rgb, depth = _frames(sensor)
                render_seconds += time.perf_counter() - read_started
                frames[name].append(rgb[0].copy())
                if args.depth_video:
                    depths[name].append(depth[0].copy())
                image = depth[0]
                centre = (int(image.shape[0] // 2), int(image.shape[1] // 2))
                traces[name].append(
                    (
                        step,
                        str(getattr(controller, "last_phase", "-")),
                        float(image[centre]),
                        tuple(int(v) for v in rgb[0, centre[0], centre[1], :3]),
                    )
                )
                if stills[name] < args.stills:
                    from PIL import Image

                    Image.fromarray(rgb[0]).save(run.path / f"{name}_step{step:04d}.png")
                    stills[name] += 1
            # Measuring is the expensive half -- a full pass over every pixel of both images -- so it runs at a
            # cadence of its own while frames are kept at every rendered step.
            if rendered % 40 == 0 or step >= args.steps - args.every:
                latest = {
                    name: measure(name, env.scene[f"camera_{name}"], env, robot, body_names, mounts[name])
                    for name in views
                }
                for name in views:
                    tracking[name] = max(tracking[name], latest[name]["position_error_mm"])
                print(
                    f"[camera] step {step:4d}  "
                    + "  ".join(
                        f"{name}: {latest[name]['distinct_colours']:4d} colours,"
                        f" background {latest[name]['background_share']:.2f},"
                        f" pose {latest[name]['position_error_mm']:.3f} mm"
                        for name in views
                    )
                )
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        print("[camera] interrupted; writing what was rendered", file=sys.stderr)
    elapsed = time.perf_counter() - started

    if not frames[views[0]]:
        run.close({"error": "no frame was rendered"})
        print("[camera] no frame was rendered", file=sys.stderr)
        return EXIT_RENDER_FAILED

    # What the tier costs when nobody asks for an image: the sensors and the renderer exist either way, so this is the
    # number that says whether declaring a camera is free. Timed after the recording so it cannot disturb it.
    cost: dict[str, float] = {}
    if args.cost_steps > 0:
        cost_started = time.perf_counter()
        for _ in range(args.cost_steps):
            env.step(controller.act(env) if controller is not None else _hold(env))
        cost["step_without_read_ms"] = 1000.0 * (time.perf_counter() - cost_started) / args.cost_steps

    ranges = {name: depth_range(depths[name]) for name in views}
    summary = {
        "views": latest,
        "at_rest": at_rest,
        "tracking_error_max_mm": tracking,
        "steps": step + 1,
        "frames": {name: len(frames[name]) for name in views},
        "seconds": elapsed,
        "render_ms_per_frame": 1000.0 * render_seconds / len(frames[views[0]]),
        "step_with_read_ms": 1000.0 * elapsed / (step + 1),
        "cost": cost,
        "changing_frames": {name: _changing(frames[name]) for name in views},
        "centre_depth_by_phase": {name: _by_phase(traces[name]) for name in views},
        # The scale the depth picture was drawn on, because a picture whose range is not written down is a picture of
        # nothing; `None` for a view that hit nothing at all, which is a measurement and not a missing entry.
        "depth_range_m": {name: None if ranges[name] is None else list(ranges[name]) for name in views},
    }
    _report(summary, views)

    if args.video:
        _videos(run.path, frames, args.fps)
    if args.depth_video:
        _depth_videos(run.path, depths, ranges, args.fps)

    failures = _failures(at_rest, tracking)
    run.write_json("camera.json", summary)
    run.close({"failed": failures} if failures else summary["views"])
    if failures:
        for failure in failures:
            print(f"[camera] {failure}", file=sys.stderr)
        return EXIT_RENDER_FAILED
    print(f"[camera] ok: {len(views)} view(s) rendered the scene their mounts describe")
    return 0


def _controller(name: str, env: MoveCupEnv):
    """Returns the controller the tool drives the scene with, or ``None`` for the hold action."""
    if name == "zero":
        return None
    from control.scripted import PickPlaceScriptedController

    controller = PickPlaceScriptedController()
    controller.reset()
    return controller


def _hold(env: MoveCupEnv):
    """Returns the action that holds the arm where it is with the gripper open."""
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    action[:, -1] = 1.0
    return action


if __name__ == "__main__":
    raise SystemExit(main())
