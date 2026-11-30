"""The path drawn on the frames a trial's cameras recorded, as PNGs and as one mp4 per view.

A still and a frame of the video are the same picture (`still_image`), which is why they live in one file and not two:
two functions would be two chances for a video and a stills row of one trial to show different trails.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from hardware.sensors.camera import CameraMount
from recording.schema import EpisodeEvent
from visualization.software import Camera, grid
from visualization.track import (
    MIN_INSET_SIDE,
    ToolPath,
    annotate,
    draw_inset,
    draw_path,
)
from visualization.video import mp4_writer

from tools.track_from_recording_cameras import origin_of, placed_camera
from tools.track_from_recording_trials import _frame_axis, stills_rows


INSET_BORDER: int = 8
"""Gap between the inset and the picture's edge [px], stated here because the tool asks whether it fits before it draws
one and the module has to be asked the same question."""


def _save(image: Image.Image, path: Path) -> int:
    """Writes one picture and returns what it costs on disk [bytes]."""
    image.save(path)
    return int(path.stat().st_size)


def inset_fits(image: Image.Image, scale: float, *, border: int = INSET_BORDER) -> bool:
    """Returns whether the plan-view inset has room in a picture of this size.

    The check is here and not left to :func:`~visualization.track.draw_inset`'s own refusal, because the two answers are
    different: a *caller* asking for an inset that cannot fit has made a mistake, and a tool drawing a run whose frames
    are 8x6 px has frames with no room for a second picture and should still write the frame. The rule is the module's
    own (`MIN_INSET_SIDE` and the same border), so the two cannot disagree about what fits.
    """
    side = max(MIN_INSET_SIDE, int(round(float(scale) * min(image.width, image.height))))
    return side + 2 * int(border) <= min(image.width, image.height)


def still_image(
    recording,
    stem: str,
    path: ToolPath,
    rotations: np.ndarray,
    *,
    view: str,
    mount: CameraMount,
    placement: str,
    row: int,
    start: int,
    whole_trial: bool,
    axis: int,
    scale: int,
    inset: bool,
    inset_scale: float,
    origin: Sequence[float] | None,
    args: argparse.Namespace,
) -> Image.Image:
    """Returns one recorded frame with the path up to that row painted on it.

    One function for a still and for a frame of the video, because they are the same picture: a still is a frame of the
    video that happens to be written as a PNG, and two functions would be two chances for the video and the stills of
    one trial to show different trails.

    Args:
        recording: The recording.
        stem: The trial's name, for the caption.
        path: The whole trial's path, whose point 0 is the trial's first row.
        rotations: ``(T, 3, 3)`` rotations, for placing the mount at this row.
        view: The view to draw.
        mount: That view's mount, carrying the lens its frames were drawn through.
        placement: How that mount is placed.
        row: Which recorded row this frame is.
        start: The trial's first row, so ``row - start`` is the path's index of it.
        whole_trial: Draw the whole path rather than the trail up to this row.
        axis: Which of the recording's environment axes holds this world's frames.
        scale: How much to enlarge the recorded frame before painting on it [-]; see :func:`placed_camera`.
        inset: Whether to paste the fixed plan view of the whole trial into a corner (`§13`).
        inset_scale: Side of that inset as a fraction of the panel's shorter side [-].
        origin: The environment's origin [m, world] for a world-fixed view; see :func:`env_origins`.
        args: The parsed command line, for the tick flags.

    Returns:
        The painted frame, with the segments it drew and the lens in its ``info``.
    """
    offset = int(row) - int(start)
    trail = path if whole_trial else path.upto(offset + 1)
    frame = recording.frame(view, row, axis)
    if int(scale) == 1:
        image = Image.fromarray(frame)
    else:
        # The frame is enlarged before anything is drawn on it, and the lens with it: at the recorded 480x270 the whole
        # path of this task's trial is about 20 px across, and a line a person can see is more than that (`§13`).
        image = Image.fromarray(frame).resize(
            (frame.shape[1] * int(scale), frame.shape[0] * int(scale)), Image.BILINEAR
        )
    camera = placed_camera(
        mount,
        placement=placement,
        position=path.positions[offset],
        rotation=rotations[offset],
        scale=int(scale),
        origin=origin,
    )
    drawn = draw_path(image, camera, trail, ticks=args.ticks, tick_fraction=args.tick_fraction)
    insets = bool(inset) and inset_fits(image, float(inset_scale))
    if insets:
        # The inset is framed on the whole trial and not on the trail, so the trail grows inside a fixed picture.
        draw_inset(image, trail, fit=path, scale=float(inset_scale))
    annotate(image, _still_caption(stem, view, int(recording.steps[row]), trail, path, camera))
    image.info["segments"] = drawn
    image.info["inset"] = insets
    # How many points were on this picture at all, which is what tells a trail that *drew nothing* from a trail of one
    # point: one point is a dot and never a segment, so a segment count alone would call the first row of every trial
    # empty.
    image.info["trail_points"] = trail.count
    image.info["lens"] = mount.lens.describe()
    return image


def write_stills(
    recording,
    event: EpisodeEvent,
    stem: str,
    path: ToolPath,
    rotations: np.ndarray,
    *,
    env: int,
    views: list[str],
    mounts: dict[str, CameraMount],
    placement: dict[str, str],
    out: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, Any]], list[int]]:
    """Writes the path on the frames a trial's cameras recorded, and a grid of them when there is more than one view.

    Args:
        recording: The recording.
        event: The episode.
        stem: The trial's name.
        path: The whole trial's path.
        rotations: ``(T, 3, 3)`` rotations, for placing a mount at one row.
        env: Which environment's trial this is.
        views: The views to draw.
        mounts: View name to its mount.
        placement: View name to how that mount is placed.
        out: Directory to write into.
        args: The parsed command line.

    Returns:
        ``(written, rows)``: part name to what was written, and the rows the stills were drawn at.

    Raises:
        TrackError: If the recording kept no frames of this environment, or of a view the caller asked for.
    """
    axis = _frame_axis(recording, env)
    span = recording.episode_rows(event)
    rows = stills_rows(recording, event, steps=args.steps, step=args.step)
    written: dict[str, dict[str, Any]] = {}
    for row in rows:
        step = int(recording.steps[row])
        panels: list[Image.Image] = []
        segments = 0
        for view in views:
            image = still_image(
                recording,
                stem,
                path,
                rotations,
                view=view,
                mount=mounts[view],
                placement=placement[view],
                row=row,
                start=span.start,
                whole_trial=bool(args.whole_trial),
                axis=axis,
                scale=int(args.scale),
                inset=bool(args.inset),
                inset_scale=float(args.inset_scale),
                origin=origin_of(recording, env),
                args=args,
            )
            file = out / f"{stem}-step{step:06d}-{view}.png"
            written[f"{view}@{step}"] = {
                "file": file.name,
                "bytes": _save(image, file),
                "segments": image.info["segments"],
                "trail_points": image.info["trail_points"],
                "view": view,
                "step": step,
                "panel": [image.width, image.height],
                "inset": bool(image.info["inset"]),
                "lens": image.info["lens"],
            }
            segments += int(image.info["segments"])
            panels.append(image)
        if args.stills and len(panels) > 1:
            file = out / f"{stem}-step{step:06d}-stills.png"
            written[f"stills@{step}"] = {
                "file": file.name,
                "bytes": _save(grid(panels), file),
                "segments": segments,
                "views": list(views),
                "step": step,
            }
    return written, rows


def write_videos(
    recording,
    event: EpisodeEvent,
    stem: str,
    path: ToolPath,
    rotations: np.ndarray,
    *,
    env: int,
    views: list[str],
    mounts: dict[str, CameraMount],
    placement: dict[str, str],
    out: Path,
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    """Writes the trail growing over every recorded frame of a trial, one video per view.

    This is a still per control step rather than a still at three sampled rows, and it is the picture the stills cannot
    be: a grasp is a *sequence*, and a trail that grows over the frames shows the hand arriving, closing and lifting in
    one thing a person can watch. It costs one painted frame per row per view and one encode, which is the same order as
    reading the frames at all.

    Args:
        recording: The recording.
        event: The episode.
        stem: The trial's name.
        path: The whole trial's path.
        rotations: ``(T, 3, 3)`` rotations, for placing a mount at one row.
        env: Which environment's trial this is.
        views: The views to draw.
        mounts: View name to its mount.
        placement: View name to how that mount is placed.
        out: Directory to write into.
        args: The parsed command line.

    Returns:
        Part name to what was written. A view whose every frame drew nothing is written anyway and says ``0``, because
        a video of a camera the trail never enters is a fact about the geometry and not a failure of the encode.
    """
    axis = _frame_axis(recording, env)
    span = recording.episode_rows(event)
    written: dict[str, dict[str, Any]] = {}
    for view in views:
        file = out / f"{stem}-{view}.mp4"
        writer = mp4_writer(file, float(recording.fps))
        segments = 0
        try:
            for row in range(span.start, span.stop):
                image = still_image(
                    recording,
                    stem,
                    path,
                    rotations,
                    view=view,
                    mount=mounts[view],
                    placement=placement[view],
                    row=row,
                    start=span.start,
                    whole_trial=bool(args.whole_trial),
                    axis=axis,
                    scale=int(args.scale),
                    inset=bool(args.inset),
                    inset_scale=float(args.inset_scale),
                    origin=origin_of(recording, env),
                    args=args,
                )
                segments += int(image.info["segments"])
                writer.append_data(np.asarray(image))
        finally:
            writer.close()
        written[f"{view}.mp4"] = {
            "file": file.name,
            "bytes": int(file.stat().st_size),
            "frames": int(span.stop - span.start),
            "segments": segments,
            "trail_points": path.count,
            "view": view,
            "panel": [int(image.width), int(image.height)],
            "inset": bool(image.info["inset"]),
            "step_range": [int(recording.steps[span.start]), int(recording.steps[span.stop - 1])],
            "lens": mounts[view].lens.describe(),
        }
    return written


def _still_caption(stem: str, view: str, step: int, trail: ToolPath, path: ToolPath, camera: Camera) -> list[str]:
    """Returns the caption of a still: which trial, which frame, how much of the path is on it, through which lens."""
    return [
        f"{stem}  view {view}  step {step}",
        f"trail {trail.count} of {path.count} points, {_length(trail):.3f} m of {_length(path):.3f} m",
        camera.lens.describe() if camera.lens is not None else "",
    ]


def _length(path: ToolPath) -> float:
    """Returns how far a path travelled [m], which is its own points' step lengths summed."""
    if path.count < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(path.positions, axis=0), axis=1).sum())
