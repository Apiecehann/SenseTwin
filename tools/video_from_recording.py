"""A recording into videos: the mp4s a run no longer writes itself.

Since Module 11 a run writes one `.rrd` and nothing else (`docs/11-recording`), because a run that writes two
artefacts holding the same frames is a run whose two artefacts can disagree. This is the other half of that decision: the
videos are *derived*, from the file, on demand — one per view plus a side-by-side one, in the order the task declared the
views.

It is deliberately a separate tool rather than a flag on the run:

* a video is a convenience for a person, and a collection of 64 environments does not need one written to be useful;
* the same file can be turned into videos later, on another machine, without a simulator or a GPU — reading a recording
  and encoding a frame is numpy, Pillow and a codec, which is why the whole path is tested in
  `tests/tools/test_video_from_recording.py` with no scene at all;
* what a run *does* pay for is reading the frames at all (`docs/07-visualization` §8), and that decision stays where
  it was: `--video`/`--no-video` on the run.

**And it is where a recording is viewed through another lens.** A recording states the lens its frames were drawn
through (`recording.schema.CameraSpec.lens`), which is what lets this tool re-project them into any other projection of
the same camera — a fisheye, a panorama — with no simulator and no second render. `--projection` and the distortion
flags are the same flags `tools/render_video.py` takes (`tools/lens_options.py`), and the source lens comes from the
file. A recording that does not declare a lens cannot be reprojected, and saying so is the whole reason the field
exists.

**Reprojection is not the only way to a wide frame, and it is the weaker one.** A run's own ray tracer draws any
projection the mount names, at full detail, because the ray grid is the caller's (`hardware.sensors.rays`,
`hardware.sensors.camera.install_lens`): a fisheye from a *run* has rays for the angles the pinhole never sampled, where
this path can only leave the fill outside the source lens' field of view. This tool's wide views exist for frames that
were already recorded, and that difference is visible in them.

**It also writes a run's *trials*, which is what a collection or an evaluation is.** One video of the whole run is the
wrong artefact for a hundred trials a few seconds long each: ``--per-episode`` writes one video per episode — a trial —
into the same directory, named by **the trial's seed and its outcome** (``seed-001043-failed-panel.mp4``), and a
``gallery.html`` beside them that groups them by outcome with the failures together
(:mod:`visualization.gallery`). The seed and the outcome come out of the recording's own episode lines, so the names
identify the *layout* and not the run that happened to write it: a trial is its seed (`runtime.trials`), and an
evaluation of a model can be opened beside the collection it was trained on trial by trial.

Usage:
    python tools/video_from_recording.py runs/<task>/<run> --out runs/<task>/<run>/video
    python tools/video_from_recording.py <run>/recording.rrd --views wrist --no-panel
    python tools/video_from_recording.py <run>/recording.rrd --projection fisheye_equidistant --fov 180
    python tools/video_from_recording.py runs/<task>/<collect-run> --per-episode

**What lives where.** This file is the tool's face: ``main`` keeps the parser and the stages of a write in their
order, and the two siblings beside it hold the work by subject -- ``tools.video_from_recording_reader`` what a path
names and the frames a row is made of (the views to write, the lens each is viewed through, one row's frames), and
``tools.video_from_recording_writer`` the two write paths, the manifest and the trial naming. Every name that was
importable from here before the split still is: the tool's own imports are kept, and everything that moved is
re-exported below.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hardware.sensors.lens import LensModel  # noqa: E402
from recording import RECORDING_SUFFIX, RecordingError, read_recording as read_recording  # noqa: E402
from tools.lens_options import add_lens_arguments, lens_from_options  # noqa: E402
from visualization.gallery import (  # noqa: E402
    GALLERY_FILE,
    GALLERY_INDEX,
    PANEL_PART,
    outcome_of,
    trial_stem,
    write_gallery,
)
from visualization.reproject import ReprojectionError, reproject  # noqa: E402
from visualization.video import VIDEO_SUBDIR, CameraRecorder  # noqa: E402
from tools.video_from_recording_reader import (  # noqa: E402
    recording_path,
    reprojected_views,
    row_frames,
    video_views,
)
from tools.video_from_recording_writer import (  # noqa: E402
    MANIFEST_FILE,
    _trial_note,
    _trial_title,
    write_trial_videos,
    write_videos,
)


def main(argv: list[str] | None = None) -> int:
    """Writes the videos of a recording.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Returns:
        ``0`` on success, ``3`` for a recording or a view that cannot be turned into a video.
    """
    parser = argparse.ArgumentParser(description="Write the videos of a recording (docs/11-recording).")
    parser.add_argument("recording", help=f"a recording{RECORDING_SUFFIX}, or the run directory holding it")
    parser.add_argument(
        "--out",
        default=None,
        help=f"directory to write the videos into (default: <recording's directory>/{VIDEO_SUBDIR})",
    )
    parser.add_argument("--views", default=None, help="comma-separated views to write (default: every view it has)")
    parser.add_argument(
        "--panel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write the side-by-side video (the default); --no-panel skips it",
    )
    parser.add_argument("--fps", type=float, default=None, help="rate to stamp the videos with (default: the run's)")
    parser.add_argument(
        "--per-episode",
        default=False, action=argparse.BooleanOptionalAction,
        help="write one video per episode instead of one per view: each is named by the trial's seed and its outcome "
        "(seed-001043-failed-panel.mp4) and gallery.html shows them all, grouped by outcome. This is what a collection "
        "or an evaluation wants, where the run is a hundred trials and not one 22-second video",
    )
    parser.add_argument(
        "--env",
        type=int,
        default=None,
        metavar="N",
        help="which of the recorded environments to write a video of (default: 0). A run that kept one world's frames "
        "has only environment 0. Not with --per-episode, which writes every episode of every world the recording kept",
    )
    add_lens_arguments(parser)
    parser.add_argument(
        "--width", type=int, default=None, help="width of a re-projected frame [px] (default: the recorded one)"
    )
    parser.add_argument(
        "--height", type=int, default=None, help="height of a re-projected frame [px] (default: the recorded one)"
    )
    args = parser.parse_args(argv)

    lens_options = {
        "projection": args.projection,
        "fov": args.fov,
        "scale": args.scale,
        "distortion": args.distortion,
        "tangential": args.tangential,
        "polynomial": args.polynomial,
        # The re-projected frame's resolution: the recorded one unless a flag says otherwise, because a re-projection of
        # an unchanged field of view should be a check on the projection and not a resampling.
        "width": args.width,
        "height": args.height,
    }
    try:
        if args.per_episode and args.env is not None:
            raise ValueError(
                f"--env {args.env} names one world to write a video of, and --per-episode writes every trial of every "
                f"world this recording kept; the two are different questions and one command cannot answer both. Drop "
                f"--env, or write one world's whole run with it and no --per-episode"
            )
        path = recording_path(Path(args.recording))
        out = Path(args.out) if args.out else path.parent / VIDEO_SUBDIR
        if args.per_episode:
            write_trial_videos(
                path,
                out,
                views=[name for name in args.views.split(",") if name] if args.views else None,
                panel=args.panel,
                fps=args.fps,
                lens_options=lens_options,
            )
            return 0
        manifest = write_videos(
            path,
            out,
            views=[name for name in args.views.split(",") if name] if args.views else None,
            panel=args.panel,
            fps=args.fps,
            env=args.env if args.env is not None else 0,
            lens_options=lens_options,
        )
    except (RecordingError, ReprojectionError, ValueError) as exc:
        print(f"[video] {exc}", file=sys.stderr)
        return 3

    written = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    files = ", ".join(f"{view} {entry['bytes'] / 1e6:.2f} MB" for view, entry in manifest["files"].items())
    if manifest["panel"] is not None:
        files = f"{files}, panel {manifest['panel']['bytes'] / 1e6:.2f} MB"
    print(
        f"[video] {written['rows']} row(s) of {path.name} -> {manifest['frames']} frame(s) at "
        f"{manifest['width']}x{manifest['height']}, environment {args.env if args.env is not None else 0} of "
        f"{written['envs']}, {manifest['fps']:.1f} fps"
    )
    viewed = written["viewed_through"]
    for view, lens in viewed.items():
        print(f"[video] {view} viewed through {LensModel.from_dict(lens).describe()}")
    print(f"[video] {files or 'no file'} in {out}")
    if manifest["note"]:
        print(f"[video] {manifest['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
