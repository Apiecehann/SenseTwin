"""The whole path drawn on its own: the plan and perspective world views, and one trial's whole picture set.

These are the pictures that need no camera and no frame, so they are the half of the tool that works on a state-only
recording; `write_trial` is here because it is the set they belong to and it is what calls the stills and the video.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image

from hardware.sensors.camera import CameraMount
from recording.schema import EpisodeEvent
from visualization.gallery import outcome_of, trial_stem
from visualization.software import BACKGROUND, Camera
from visualization.track import (
    ORIGIN_TRIAD_M,
    ToolPath,
    annotate,
    draw_origin,
    draw_path,
    path_numbers,
    perspective_camera,
    plan_camera,
)

from tools.track_from_recording_pictures import _save, write_stills, write_videos
from tools.track_from_recording_trials import _epoch, trial_track


def write_world_views(
    stem: str, path: ToolPath, numbers: dict, *, out: Path, args: argparse.Namespace
) -> dict[str, dict[str, Any]]:
    """Writes the plan and perspective views of one trial's whole path.

    Args:
        stem: The trial's name.
        path: The path.
        numbers: What :func:`visualization.track.path_numbers` said about it.
        out: Directory to write into.
        args: The parsed command line.

    Returns:
        Part name to what was written.
    """
    cameras = {
        "plan": plan_camera(path, width=args.width, height=args.height, margin=args.margin),
        "perspective": perspective_camera(
            path,
            width=args.width,
            height=args.height,
            fov_deg=args.fov,
            margin=args.margin,
            azimuth_deg=args.azimuth,
            elevation_deg=args.elevation,
        ),
    }
    written: dict[str, dict[str, Any]] = {}
    for name, camera in cameras.items():
        image = Image.new("RGB", (camera.width, camera.height), BACKGROUND)
        drawn = draw_path(image, camera, path, ticks=args.ticks, tick_fraction=args.tick_fraction)
        origin = draw_origin(image, camera)
        annotate(image, _world_caption(stem, numbers, name, camera, origin=origin))
        file = out / f"{stem}-{name}.png"
        written[name] = {
            "file": file.name,
            "bytes": _save(image, file),
            "segments": drawn,
            "lens": camera.lens.describe() if camera.lens is not None else None,
            "origin_triad_m": ORIGIN_TRIAD_M if origin else None,
        }
    return written


def _world_caption(stem: str, numbers: dict, name: str, camera: Camera, *, origin: bool) -> list[str]:
    """Returns the caption of a world view: what it is of, how big the motion was, and what the picture is at."""
    lines = [
        f"{stem}  {name} view",
        f"{numbers['points']} points, length {numbers['length_m']:.3f} m, "
        f"straight {numbers['straight_line_m']:.3f} m",
    ]
    speed = numbers.get("peak_speed_m_s")
    if speed is not None:
        lines.append(f"duration {numbers['duration_s']:.2f} s, peak {float(speed):.3f} m/s")
    extent = numbers["extent_m"]
    lines.append(f"extent x {extent['x']:.3f} y {extent['y']:.3f} z {extent['z']:.3f} m")
    if name == "plan":
        lines.append(
            f"orthographic, looking down world -z, up +y; world origin axes {ORIGIN_TRIAD_M * 1000:.0f} mm"
            if origin
            else "orthographic, looking down world -z, up +y"
        )
    else:
        lines.append(f"perspective {camera.lens.describe() if camera.lens is not None else ''}")
    return lines


def write_trial(
    recording,
    event: EpisodeEvent,
    *,
    env: int,
    views: list[str],
    mounts: dict[str, CameraMount],
    placement: dict[str, str],
    out: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Writes one trial's whole picture set and returns its entry in the manifest.

    Args:
        recording: The recording.
        event: The episode.
        env: Which environment's trial this is.
        views: The views to draw the stills of.
        mounts: View name to its mount.
        placement: View name to how that mount is placed.
        out: Directory to write into.
        args: The parsed command line.

    Returns:
        The manifest entry: the trial's name and flags, the numbers behind its path, and what each picture is called
        and how many of the path's segments it actually drew.
    """
    seed = event.extra.get("seed")
    outcome = outcome_of(success=bool(event.success), terminated=_epoch(event))
    stem = trial_stem(None if seed is None else int(seed), episode=event.index, outcome=outcome)
    path, rotations = trial_track(recording, event, env=env, arm=int(args.arm))
    numbers = path_numbers(path, fps=float(recording.fps))
    files: dict[str, dict[str, Any]] = {}
    rows: list[int] = []
    if args.world:
        files.update(write_world_views(stem, path, numbers, out=out, args=args))
    if views and (args.overlay or args.stills):
        stills, rows = write_stills(
            recording,
            event,
            stem,
            path,
            rotations,
            env=env,
            views=views,
            mounts=mounts,
            placement=placement,
            out=out,
            args=args,
        )
        files.update(stills)
    if views and args.video:
        files.update(
            write_videos(
                recording,
                event,
                stem,
                path,
                rotations,
                env=env,
                views=views,
                mounts=mounts,
                placement=placement,
                out=out,
                args=args,
            )
        )
    return {
        "stem": stem,
        "outcome": outcome,
        "seed": None if seed is None else int(seed),
        "trial": None if event.extra.get("trial") is None else int(event.extra["trial"]),
        "episode": int(event.index),
        "env": int(env),
        "success": bool(event.success),
        "arm": int(args.arm),
        "rows": rows,
        "steps": [int(recording.steps[row]) for row in rows],
        "path": numbers,
        "files": files,
    }
