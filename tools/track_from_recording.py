"""A recording into a trial's tool path: where the hand went, and the frames it went through.

A run writes one `.rrd` holding every control step's measured tool poses and the frames its cameras saw
(`docs/11-recording`), so a path is something that file already contains. This tool draws it, and it needs no simulator,
no renderer and no camera tier: it reads two channels, converts a quaternion to a rotation matrix, projects through a
lens and writes PNGs.

It is a separate tool for the reason `tools/video_from_recording.py` is: a picture of a path is something a person asks
for afterwards, of a run that already happened, on a machine that may not be the one that ran it.

**Two kinds of picture, and one of them needs more than the file.**

* The **world views** — a plan view at a scale in metres and a perspective view from the side of the workspace the task's
  own scene camera stands on — are drawn from the poses alone, so they work on a run with no camera at all.
* The **stills** draw the same path on the frame the camera recorded, which is where "where did it go" becomes "where did
  it go *in the picture*". A recording states each view's **lens** and not its **pose** (`recording.schema.CameraSpec`),
  because a lens is what turns a direction into a pixel and a pose is what turns a world point into a direction; so the
  pose comes from the **camera's own statement**, which the run wrote into its task spec —
  `spec.metadata.camera_mounts` carries the frame a camera is bolted to, where it stands in it and what it aims at,
  per view (`tasks.spec.stated_mount`) — and :func:`mounts_for` rebuilds each view's entry from it and resolves it
  through :func:`hardware.sensors.camera.camera_mounts`. A mount whose bind is the arm's `ee_body` is placed by the
  recorded tool pose — the wrist camera is that one, which is why a wrist frame needs nothing but the file — a mount
  bound to the world is placed by its own transform, and a mount on any other frame is **refused**, because that frame's
  pose is not in the recording and a camera placed by a guess draws a plausible picture of the wrong place.

The lens drawn through is the **recording's**, not the mount's: a run states the lenses its frames were drawn through
and may have stated a fisheye where the sheet's entry carries a pinhole (`tasks.cfg.SensorsCfg`), and a re-framed camera
drawn at its old optics would put the path in the wrong pixel.

Usage:
    python tools/track_from_recording.py runs/<task>/<run> --seed 1043
    python tools/track_from_recording.py <run>/recording.rrd --list
    python tools/track_from_recording.py <run>/recording.rrd --all --no-overlay

**What lives where.** This file is the tool's face: ``main`` keeps the parser and the stages of a recording in their
order, ``_report`` prints what they wrote, and the siblings beside it hold the work by subject --
``tools/track_from_recording_trials`` what a recording holds as trials and paths,
``tools/track_from_recording_cameras`` the mounts a path is projected through,
``tools/track_from_recording_pictures`` the stills and the videos on the recorded frames, and
``tools/track_from_recording_views`` the world views and one trial's whole set. Every name that was importable from
here before the split still is: the tool's own imports are kept, and everything that moved is re-exported below.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from export.episode import RobotSpec  # noqa: E402
from export.rotations import quat_to_matrix  # noqa: E402
from hardware.sensors.camera import (  # noqa: E402
    CAMERA_KIND,
    ROBOT_PRIM_NAME,
    CameraMount,
    CameraPose,
    bind_segments,
    camera_mounts,
)
from hardware.sensors.kinds import SensorCfg  # noqa: E402
from hardware.sensors.lens import LensModel  # noqa: E402
from recording import RECORDING_SUFFIX, RecordingError, read_recording, recording_path  # noqa: E402
from recording.schema import STATE_POSE, EpisodeEvent  # noqa: E402
from visualization.gallery import outcome_of, trial_stem  # noqa: E402
from visualization.software import BACKGROUND, Camera, grid  # noqa: E402
from visualization.track import (  # noqa: E402
    MIN_INSET_SIDE,
    ORIGIN_TRIAD_M,
    ToolPath,
    TrackError,
    annotate,
    draw_inset,
    draw_origin,
    draw_path,
    path_numbers,
    perspective_camera,
    plan_camera,
)
from visualization.video import mp4_writer  # noqa: E402

from tools.track_from_recording_cameras import (  # noqa: E402
    _stated_cameras,
    env_origins,
    mounts_for,
    origin_of,
    placed_camera,
    placement_of,
)
from tools.track_from_recording_pictures import (  # noqa: E402
    INSET_BORDER,
    _length,
    _save,
    _still_caption,
    inset_fits,
    still_image,
    write_stills,
    write_videos,
)
from tools.track_from_recording_trials import (  # noqa: E402
    POSE_WIDTH,
    TOOL_AXIS,
    _epoch,
    _frame_axis,
    _list_trials,
    _trials_of,
    stills_rows,
    trial_path,
    trial_track,
)
from tools.track_from_recording_views import (  # noqa: E402
    _world_caption,
    write_trial,
    write_world_views,
)

TRACK_SUBDIR: str = "track"
"""The directory a run's track pictures go into [-], beside its other artefacts. A tool's output, not a run's."""

MANIFEST_FILE: str = "track.json"
"""What the tool writes beside the pictures: the numbers behind them, and what drew each one."""


def main(argv: list[str] | None = None) -> int:
    """Draws a trial's tool path, and the path on the frames it went through.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Returns:
        ``0`` on success, ``3`` for a recording, a trial or a view that cannot be turned into a picture.
    """
    parser = argparse.ArgumentParser(description="Draw a trial's tool path from a recording (docs/07-visualization).")
    parser.add_argument("recording", help=f"a recording{RECORDING_SUFFIX}, or the run directory holding it")
    parser.add_argument(
        "--out",
        default=None,
        help=f"directory to write the pictures into (default: <recording's directory>/{TRACK_SUBDIR})",
    )
    parser.add_argument(
        "--env",
        type=int,
        default=None,
        metavar="N",
        help="which environment's trial to draw (default: the one whose frames the recording kept). A run that kept one "
        "world's frames has only that world to draw",
    )
    parser.add_argument("--arm", type=int, default=0, help="which arm's tool pose to draw (default: 0)")
    # One statement of which trial: by position, by seed, or "all of them" — the three answer the same question, and a
    # command that passes two of them has not said which trial it wants.
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--trial", type=int, default=None, metavar="N", help="which of this world's trials to draw (default: the first)"
    )
    selection.add_argument("--seed", type=int, default=None, help="draw the trial at this seed instead of by index")
    selection.add_argument(
        "--all",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="draw every trial of the world instead of just one (default: off, which draws the first)",
    )
    parser.add_argument("--list", action="store_true", help="print the trials this recording holds and write nothing")
    parser.add_argument(
        "--world",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write the plan and perspective views of the whole path (the default); --no-world skips them",
    )
    parser.add_argument(
        "--overlay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="draw the path on the recorded frames (the default); --no-overlay writes no stills",
    )
    parser.add_argument(
        "--stills",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="tile one step's stills into one picture when a recording has more than one view (the default)",
    )
    parser.add_argument(
        "--video",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="write the trail growing over every recorded frame, one mp4 per view (default: off, which writes only the "
        "still rows `--steps` names)",
    )
    parser.add_argument("--views", default=None, help="comma-separated views to draw the stills of (default: every view it has)")
    parser.add_argument(
        "--scale",
        type=int,
        default=2,
        metavar="N",
        help="enlarge a recorded frame N times before painting on it and draw at the enlarged resolution (default: 2). "
        "A recorded frame is 480x270 for the shipped mounts and the whole path of a trial is about 20 px across it, "
        "which is a line a person does not see; the lens is the same optics on the larger grid, so nothing moves",
    )
    parser.add_argument(
        "--inset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="paste a fixed plan view of the whole trial into a corner of every still and every frame (the default): "
        "the one part of a picture that does not depend on where the camera was pointing",
    )
    parser.add_argument(
        "--inset-scale",
        type=float,
        default=0.35,
        help="side of that inset as a fraction of the panel's shorter side (default: 0.35)",
    )
    parser.add_argument("--steps", type=int, default=3, help="how many rows to draw a still at, spread evenly (default: 3)")
    parser.add_argument("--step", type=int, default=None, metavar="K", help="draw one still at this control step instead")
    parser.add_argument(
        "--whole-trial",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="draw the whole path on every frame instead of the trail up to that step (default: the trail, because a "
        "still is what the run had done by then)",
    )
    parser.add_argument("--width", type=int, default=960, help="width of a world view [px] (default: 960)")
    parser.add_argument("--height", type=int, default=540, help="height of a world view [px] (default: 540)")
    parser.add_argument("--margin", type=float, default=0.15, help="border around the path, as a fraction of its extent (default: 0.15)")
    parser.add_argument("--fov", type=float, default=45.0, help="horizontal field of view of the perspective view [deg] (default: 45)")
    parser.add_argument("--azimuth", type=float, default=-52.0, help="where the perspective view stands, in the world's x-y plane [deg] (default: -52)")
    parser.add_argument("--elevation", type=float, default=30.0, help="how high the perspective view stands [deg] (default: 30)")
    parser.add_argument("--ticks", type=int, default=12, help="how many orientation ticks to draw over the path (default: 12)")
    parser.add_argument(
        "--tick-fraction",
        type=float,
        default=0.06,
        help="tick length as a fraction of the path's own diagonal (default: 0.06)",
    )
    args = parser.parse_args(argv)

    try:
        path = recording_path(Path(args.recording))
        recording = read_recording(path)
        env = int(args.env) if args.env is not None else recording.env_index
        if not 0 <= env < recording.num_envs:
            raise TrackError(
                f"--env {env} is not one of this recording's {recording.num_envs} environment(s), which are 0.."
                f"{recording.num_envs - 1}"
            )
        if args.list:
            _list_trials(recording, env)
            return 0

        trials = _trials_of(recording, env, args)
        views = [name for name in args.views.split(",") if name] if args.views else list(recording.views)
        drawing_stills = bool(args.overlay or args.stills or args.video)
        unknown = [view for view in views if view not in recording.views]
        if drawing_stills and unknown:
            raise TrackError(
                f"--views names {unknown}, which this recording kept no colour frames of; it kept "
                f"{list(recording.views)}"
            )
        mounts = mounts_for(recording, views) if drawing_stills and views else {}
        ee_body = RobotSpec.from_dict(recording.schema.robot).arms[int(args.arm)].ee_body
        placement = {view: placement_of(mount, ee_body=ee_body) for view, mount in mounts.items()}
        world_fixed = {view for view, how in placement.items() if how == "world"}
        origins = env_origins(recording)

        out = Path(args.out) if args.out else path.parent / TRACK_SUBDIR
        out.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []
        skipped: list[int] = []
        for world, event in trials:
            has_frames = recording.frame_axis(world) is not None
            if drawing_stills and not has_frames and not args.world:
                # Nothing left to draw for this trial: no world views were asked for and there are no frames to paint
                # the path on. A trial that *does* have world views is still drawn, because those come from the poses.
                skipped.append(world)
                continue
            entries.append(
                write_trial(
                    recording,
                    event,
                    env=world,
                    views=views if (drawing_stills and has_frames) else [],
                    mounts=mounts,
                    placement=placement,
                    out=out,
                    args=args,
                )
            )
    except (RecordingError, TrackError, ValueError) as exc:
        print(f"[track] {exc}", file=sys.stderr)
        return 3

    manifest = {
        "recording": str(path),
        "task": recording.schema.task,
        "fps": float(recording.fps),
        "environment": None if args.all else env,
        "environments": [world for world, _event in trials],
        "arm": int(args.arm),
        "views": views if drawing_stills else [],
        "placement": placement,
        "lenses": {
            view: (
                "the recording's"
                if recording.schema.camera(view).lens is not None
                else "the recording's own statement, which declares no lens for it"
            )
            for view in mounts
        },
        "note": " ".join(
            clause
            for clause in (
                (
                    f"{len(skipped)} trial(s) ran in a world this recording kept no frames for ({sorted(skipped)}), so "
                    f"they have no picture; `--video-env all` records every world's (docs/11-recording §4)"
                    if skipped
                    else ""
                ),
                (
                    f"this recording states no environment origins, so the world-fixed view(s) {sorted(world_fixed)} "
                    f"are placed in the environment's own frame: their stills are shifted by that environment's origin. "
                    f"A run writes them (`tools/run_task.py`) and this one was recorded before it did"
                    if world_fixed and not origins and recording.num_envs > 1
                    else ""
                ),
            )
            if clause
        )
        or None,
        "env_origins": origins or None,
        "world_views": bool(args.world),
        "scale": int(args.scale),
        "inset": {"scale": float(args.inset_scale)} if args.inset else None,
        "trail": "the whole trial" if args.whole_trial else "up to the still's own step",
        "trials": entries,
    }
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _report(entries, out, manifest)
    return 0


def _report(entries: list[dict[str, Any]], out: Path, manifest: dict[str, Any]) -> None:
    """Prints what was written: one line per trial, then what each still projected through."""
    for entry in entries:
        numbers = entry["path"]
        extent = numbers["extent_m"]
        files = ", ".join(f"{name} {item['bytes'] / 1e3:.1f} kB" for name, item in entry["files"].items())
        print(
            f"[track] {entry['stem']}: {numbers['points']} point(s), {numbers['length_m']:.3f} m, extent "
            f"{extent['x']:.3f} x {extent['y']:.3f} x {extent['z']:.3f} m -> {files or 'no picture'}"
        )
        if not entry["files"]:
            print(f"[track] WARNING: {entry['stem']} drew nothing", file=sys.stderr)
    for view, where in manifest["lenses"].items():
        print(f"[track] stills of {view} project through the lens of {where}")
    if manifest["env_origins"]:
        print(f"[track] environments placed at {manifest['env_origins']} in the world")
    if manifest["note"]:
        print(f"[track] {manifest['note']}", file=sys.stderr)
    blank = [
        f"{entry['stem']}:{name}"
        for entry in entries
        for name, item in entry["files"].items()
        if item.get("view") is not None and item["segments"] == 0 and int(item.get("trail_points", 2)) > 1
    ]
    if blank:
        print(
            f"[track] WARNING: {len(blank)} still(s) drew no segment of the path ({', '.join(blank)}): that trail is "
            f"behind the camera's lens or outside the angle it is modelled for, and the frame is written as the camera "
            f"recorded it (docs/07-visualization §13)",
            file=sys.stderr,
        )
    if not manifest["views"]:
        print(
            "[track] this recording kept no colour frames, so only the world views are written; a run records frames "
            "with `--video` (docs/11-recording §4)"
        )
    print(f"[track] {len(entries)} trial(s) in {out} ({out / MANIFEST_FILE} is the same numbers as data)")


if __name__ == "__main__":
    raise SystemExit(main())
