"""Replaying a recorded run: the same poses, drawn again under another look.

A recording holds where every body of its scene was (``docs/11-recording`` §9), so the geometry of a run can be drawn
again without integrating anything — write the poses back, run the kinematics forward, read the cameras. What that
buys is measured: a physical control step of this stack's own play scene is **86.8 ms** and a replay tick is **2.18 ms**
(``tests/integration/test_pose_replay.py``). What it is *for* is the study this repository exists to run: one
collection, drawn as many times as there are looks, lights or paints to vary, on the same trajectories.

**What it writes is a run directory per variant**, holding a complete recording: the input's rows, channels and episode
closings, and the variant's frames. The replay is therefore a recording like any other, so it plugs into what already
reads one — ``tools/video_from_recording.py`` turns it into what a person watches and ``tools/convert_run.py`` turns it
into a dataset — and the state, the actions and the outcomes in it are the ones that were *recorded*, not re-derived
from a second simulation.

**Presentation is a separate output.** `--presentation-out` renders native-resolution MP4s directly from the
recorded poses. It validates the original config first, then changes only the cameras' pixel grids and recording
roles. It writes no replacement sensor dataset; the policy's original observations and outcomes stay unchanged.

**No physics runs.** Each row writes the robot's joints and every body's pose into the simulation and forwards the
kinematics (``NewtonManager.forward``), which is what carries them to the renderer: a written pose draws nothing on its
own, because the mask a write sets is consumed by a step. Nothing is integrated, so a replay cannot drift from the run
it replays — the poses are absolute per row.

**The camera is forced due once per row.** A camera renders where its frame is read, and only where the scene has moved
on since the last read — a camera states no period of its own (``hardware.sensors.camera.CAMERA_UPDATE_PERIOD``). A
replay takes no steps, so the tool advances each camera's own clock before reading it, or the read hands back the frame
it already had. **A backend that keeps its own copy of the scene needs the other half of the same statement**, and the
tool hands over both in one call: that copy is synced at most once per *physics step*, and a replay never steps, so the
cadence is cleared per row too (``RenderContext.reset_transform_cadence``, the stack's own name for a pause with no
physics). The Warp tracer reads the state itself; clearing the shared cadence is harmless for it (``docs/11-recording`` §9).

**It draws a collection that kept no camera**, which is what makes the split a two-step collect: ``--no-camera``
(``docs/02-tasks`` §12) pays for physics and stores the trajectory, and this draws the frames afterwards, once per look.
Such a recording names the views it would have carried in its identity rather than its schema — a run that built no
camera has no frame to declare one by — and the gate on the rebuilt scene is then ``TaskSpec.geometry_hash`` rather than
``spec_hash``, because a camera-free run has no camera group and the full hash includes one
(``docs/11-recording`` §13).

**What it refuses**, by name, because each of them is a replay of a run this file cannot be:

* a recording with no ``scene/<body>/pose`` channel — one written before every run recorded them (§9), which holds its
  run's geometry nowhere;
* a rebuilt scene that is not the recording's: the ``spec_hash`` the recording states is compared with the one the built
  environment publishes, and a view the recording keeps frames of but this scene does not carry is refused. A different
  observation surface is a different dataset, so it is not a thing to draw by accident. A recording that kept no frames
  is gated the same way one axis over — on ``geometry_hash`` and on the views it declared;
* a recording that keeps no camera frames *and* declares no views, which is a run with nothing to draw again: that is
  what `--no-video` writes, and there is nothing left in the file that says what to look through.

Usage:
    python tools/replay_render.py --recording runs/<task>/<run> --task-config examples/configs/isaac-rtx.yml \\
        --appearance-seed 7 --appearance-seed 8

**What lives where.** This file is the tool's face: ``main`` and the parser it reads its own arguments with stay
here, and the siblings beside it hold what they call — ``tools/replay_render_reader`` what a recording and its run
state (the observation blocks the columns are, the bodies it holds a pose for, the views it keeps frames of and the
ones it only declares, and the frame-worlds choice), and ``tools/replay_render_scene`` the built scene and the
drawing pass (the sensors, the poses written back, the row copied, the scene gate and ``replay`` itself). Every name
that was importable from here before the split still is: it is re-exported below.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

# The repository root ahead of this file's own directory, which is the bootstrap every tool here opens with: `tools/`
# holds a `deps.py` that would otherwise shadow the `deps` package the stack imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from export.episode import ObservationBlock  # noqa: E402
from export.record import BatchStep  # noqa: E402
from hardware.sensors.camera import CAMERA_ENTITY_PREFIX, camera_entity_name, frames_from_sensor  # noqa: E402
from hardware.sensors.views import read_views_config  # noqa: E402
from logger import EpisodeRecord, RunDir, RunInfo  # noqa: E402
from recording.reader import Recording, read_recording, recording_path  # noqa: E402
from recording.recorder import RunRecorder  # noqa: E402
from recording.schema import (  # noqa: E402
    ACTION_GRIPPER,
    ACTION_JOINT,
    ACTION_POSE,
    ENCODING_JPEG,
    FRAME_ENCODINGS,
    ROLE_OBSERVATION,
    ROLE_SCENE,
    STATE_GRIPPER,
    STATE_JOINT,
    STATE_POSE,
    RecordingError,
    observation_path,
    scene_path,
)
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.config_file import ConfigFileError, read_task_config  # noqa: E402
from tasks.registry import load_cfg, load_env  # noqa: E402
from tools.run_task import resolve_cameras  # noqa: E402
from tools.replay_render_reader import (  # noqa: E402
    declared_views,
    frame_views,
    frame_worlds,
    observation_blocks_of,
    pose_bodies,
    variant_tag,
)
from tools.replay_render_scene import (  # noqa: E402
    _draw_frames,
    _episode_record,
    _sensors,
    _snapshot,
    _write_poses,
    camera_views_of,
    check_scene,
    replay,
)

__all__ = ["main", "observation_blocks_of", "pose_bodies", "variant_tag"]


EXIT_OK = 0
"""Every variant was written."""

EXIT_USAGE = 3
"""The arguments, the recording or the rebuilt scene say this replay cannot be made."""

REPLAY_TASK = "replay"
"""The ``mode`` a replayed run records itself as [-], so a run directory says how it was made."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the command line.

    Args:
        argv: Arguments, or ``None`` for ``sys.argv[1:]``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        prog="replay_render.py",
        description=(
            "Draw a recorded run again from its own poses, under another appearance, with no physics. One run "
            "directory per appearance seed, each holding a complete recording."
        ),
    )
    parser.add_argument("--recording", required=True, help="the run directory or .rrd to replay")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--task-config", help="the config file that built the recorded scene")
    selection.add_argument("--task", help="registered task ID using its Python configuration")
    parser.add_argument("--sensor-config", default=None, help="the sensor file the run used, if it used one")
    parser.add_argument(
        "--appearance-seed",
        type=int,
        action="append",
        default=None,
        help=(
            "an appearance to draw the whole recording under; repeat for more than one. It is the seed of the draw, so "
            "the same seed is the same look. Given none, one run is written that draws nothing and re-draws the scene's "
            "own look (default: none)"
        ),
    )
    parser.add_argument("--out", default="runs", help="directory the replayed runs are created in (default: runs)")
    parser.add_argument("--tag", default=None, help="the run directory's tag (default: one per appearance seed)")
    parser.add_argument("--num-envs", type=int, default=None, help="environments to build (default: the recording's)")
    parser.add_argument(
        "--num-steps", type=int, default=None, help="replay only the first N rows (default: every row)"
    )
    parser.add_argument(
        "--video-env",
        default=None,
        help="which world's frames to keep, or 'all' (default: the recording's own choice)",
    )
    parser.add_argument(
        "--video-encoding",
        default=None,
        choices=FRAME_ENCODINGS,
        help=f"how colour frames are stored (default: the recording's own, else {ENCODING_JPEG})",
    )
    parser.add_argument(
        "--physics-preset",
        default="precise",
        help="the named resolution the scene is built at; no physics is stepped, so this shapes the scene only "
        "(default: precise)",
    )
    parser.add_argument("--warmup-frames",type=int,default=64,help="unrecorded render frames at the first pose (default: 64)")
    parser.add_argument("--presentation-out", default=None,
                        help="write native-resolution MP4 presentation to an empty directory instead of a dataset (default: none)")
    parser.add_argument("--presentation-config", default=None,
                        help="extra presentation cameras and lighting YAML (default: none)")
    parser.add_argument("--presentation-view", action="append", default=None,
                        help="render only this named source/added presentation view; repeat for more (default: all)")
    parser.add_argument("--render-long-edge", type=int, default=2048,
                        help="presentation render long edge in pixels, preserving aspect ratio (default: 2048)")
    parser.add_argument("--crf", type=int, default=16,
                        help="presentation H.264 constant rate factor, 0..51 (default: 16)")
    parser.add_argument("--seed", type=int, default=7, help="the instance seed recorded in the run (default: 7)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the tool.

    Args:
        argv: Command line arguments, or ``None`` for ``sys.argv[1:]``.

    Returns:
        ``0`` when every variant was written, ``3`` when the arguments, the recording or the rebuilt scene refuse.
    """
    args = parse_args(argv)
    if args.presentation_config and not args.presentation_out:
        print("[replay] --presentation-config requires --presentation-out", file=sys.stderr)
        return EXIT_USAGE
    if args.presentation_view and not args.presentation_out:
        print("[replay] --presentation-view requires --presentation-out", file=sys.stderr)
        return EXIT_USAGE
    if args.warmup_frames<0:
        print("[replay] --warmup-frames must be non-negative",file=sys.stderr)
        return EXIT_USAGE
    try:
        source = recording_path(args.recording)
        recording = read_recording(source)
    except (RecordingError, FileNotFoundError, ValueError) as exc:
        print(f"[replay] {exc}", file=sys.stderr)
        return EXIT_USAGE

    bodies = pose_bodies(recording)
    if not bodies:
        print(
            f"[replay] {source} holds no scene poses, so there is no geometry to draw again: every run records them now, "
            f"one `scene/<body>/pose` channel per body, and a recording written before that has nowhere to read a pose "
            f"from. Collect again with this version of the framework",
            file=sys.stderr,
        )
        return EXIT_USAGE
    if not recording.schema.cameras and not declared_views(recording):
        print(
            f"[replay] {source} keeps no camera frames and declares no camera views, so it is a run with nothing to "
            f"draw: a recording that holds poses but no frames declares the views a drawing rebuilds (`--no-camera` "
            f"records them, docs/02-tasks section 12), and one made with the frames turned off (`--no-video`) keeps "
            f"neither",
            file=sys.stderr,
        )
        return EXIT_USAGE

    try:
        if args.task_config is not None:
            config_file = read_task_config(args.task_config)
            cfg = config_file.build()
            task_id = config_file.task_id
        else:
            task_id = args.task
            cfg = load_cfg(task_id)()
        sensor_file = read_views_config(args.sensor_config) if args.sensor_config else None
        resolve_cameras(cfg, sensor=sensor_file, projection=None, fov=None, observe=None)
    except (ConfigFileError, ValueError) as exc:
        print(f"[replay] {exc}", file=sys.stderr)
        return EXIT_USAGE

    num_envs = int(recording.num_envs) if args.num_envs is None else int(args.num_envs)
    if num_envs != int(recording.num_envs):
        print(
            f"[replay] --num-envs is {num_envs} and this recording holds {recording.num_envs} environment(s); a replay "
            f"draws the worlds that were recorded, so the two widths are one number",
            file=sys.stderr,
        )
        return EXIT_USAGE

    recorded_views = list(frame_views(recording))
    # **A pad's picture is not drawn again, and it is dropped rather than refused.** A pad's frames are the read its
    # *own* renderer takes of the gel, and a recording holds the rigid bodies and not the particles: a rebuilt pad
    # stands at rest, so a drawing of one would be a picture of a press that is not there. Which of the recording's
    # views are pads is the config's own answer — the same entry whose kind the runner reads a frame through — and the
    # rest of the run is drawn as it always was, because a padded run is otherwise replayable.
    pad_views = tuple(str(entry.name) for entry in cfg.sensors.pad_entries())
    skipped_views = [view for view in recorded_views if view in pad_views]
    if skipped_views:
        print(
            f"[replay] not drawn again: {', '.join(skipped_views)} (a pad's picture is its own renderer's read of the "
            f"gel, and a recording holds no gel; `docs/11-recording` §10)"
        )
        recorded_views = [view for view in recorded_views if view not in pad_views]
    # The views the *replay* draws: the recording's own frames when it has them, and the ones it declared when it does
    # not — which is the state-only case a second pass exists for. The declared views are the run's statement of what a
    # drawing rebuilds, so a frames-less recording is drawn through exactly those.
    drawn_views = recorded_views or list(declared_views(recording))
    # How a view's frames are stored: declared for a view the recording holds, and colour for one it only stated, since
    # a state-only run rendered nothing and so stored neither a depth plane nor a raw frame to inherit a choice from.
    data_types = {camera.view: tuple(camera.data_types) for camera in recording.schema.cameras}
    for view in drawn_views:
        data_types.setdefault(view, ("rgb",))
    seeds: list[int | None] = list(args.appearance_seed) if args.appearance_seed else [None]
    if args.tag is not None and len(seeds) > 1:
        print(
            f"[replay] --tag is {args.tag!r} and {len(seeds)} appearances were asked for; one tag for several runs is "
            f"one directory for several runs, and the second would overwrite the first. Leave the tag out, which names "
            f"each variant after its own seed, or replay one seed at a time",
            file=sys.stderr,
        )
        return EXIT_USAGE
    try:
        frame_envs, env_index = frame_worlds(args.video_env, num_envs, recording)
    except RecordingError as exc:
        print(f"[replay] {exc}", file=sys.stderr)
        return EXIT_USAGE
    frame_encoding = args.video_encoding or (
        recording.schema.cameras[0].encoding if recording.schema.cameras else ENCODING_JPEG
    )
    if frame_encoding not in FRAME_ENCODINGS:
        frame_encoding = ENCODING_JPEG
    rows = int(recording.rows) if args.num_steps is None else min(int(args.num_steps), int(recording.rows))
    if args.num_steps is not None and int(args.num_steps) > int(recording.rows):
        print(
            f"[replay] --num-steps is {args.num_steps} and this recording holds {recording.rows} row(s); replaying all "
            f"of them",
            file=sys.stderr,
        )

    replay_seed = int(recording.identity.get("seed", args.seed)) if args.presentation_out else int(args.seed)
    instance = InstanceCfg(num_envs=num_envs, physics_preset=args.physics_preset, seed=replay_seed)
    instance.apply(cfg)
    if args.presentation_out is not None:
        if args.appearance_seed or args.tag or args.video_env is not None:
            print("[replay] presentation uses the source config and all recorded episodes; omit --appearance-seed, --tag and --video-env", file=sys.stderr)
            return EXIT_USAGE
        from tools.replay_presentation import render_presentation
        try:
            render_presentation(
                recording, cfg, load_env(task_id), out=args.presentation_out,
                rows=rows, long_edge=args.render_long_edge, crf=args.crf,
                warmup_frames=getattr(args, "warmup_frames", 64),
                presentation_config=args.presentation_config,
                presentation_views=args.presentation_view,
            )
        except (RecordingError, ValueError) as exc:
            print(f"[replay] {exc}", file=sys.stderr)
            return EXIT_USAGE
        return EXIT_OK
    env = load_env(task_id)(cfg)
    try:
        try:
            check_scene(env, recording, recorded_views)
        except RecordingError as exc:
            print(f"[replay] {exc}", file=sys.stderr)
            return EXIT_USAGE

        for seed in seeds:
            info = RunInfo(
                task_id=task_id,
                mode=REPLAY_TASK,
                seed=int(args.seed),
                num_envs=num_envs,
                tag=args.tag or variant_tag(seed),
                extra={"replay_of": str(source), "appearance_seed": seed},
            )
            run = RunDir(args.out, info)
            started = time.perf_counter()
            complete = False
            try:
                run.write_json("config.json", cfg.to_dict())
                run.write_json("instance.json", instance.as_dict())
                try:
                    manifest = replay(
                        recording,
                        env,
                        run=run,
                        seed=seed,
                        rows=rows,
                        frame_encoding=frame_encoding,
                        frame_envs=frame_envs,
                        env_index=env_index,
                        warmup_frames=args.warmup_frames,
                        views=tuple(drawn_views),
                    )
                except (RecordingError, RuntimeError, ValueError) as exc:
                    run.write_json("recording.json", {"error": str(exc)})
                    print(f"[replay] {run.path}: {exc}", file=sys.stderr)
                    return EXIT_USAGE
                run.write_json("recording.json", manifest)
                complete = True
            finally:
                run.close(
                    {
                        "task_id": task_id,
                        "mode": REPLAY_TASK,
                        "rows": rows,
                        "wall_s": time.perf_counter() - started,
                        "complete": complete,
                    }
                )
            print(
                f"[replay] look {variant_tag(seed)}: {manifest['rows']} row(s), {manifest['frames']} frame(s), "
                f"{manifest['episodes']} episode(s) -> {run.path}"
            )
    finally:
        env.close()
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
