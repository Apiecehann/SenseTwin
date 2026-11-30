"""A recording's frames into videos: one per view, one per trial, and the manifest beside them.

``write_videos`` writes a whole run's videos and ``write_trial_videos`` writes one per episode and the gallery that
groups them; both hand their frames to :class:`visualization.video.CameraRecorder`, and what they wrote is written down
in ``MANIFEST_FILE``. The face (``tools.video_from_recording``) keeps ``main`` and the stages of a write.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sensetwin.learning.recording import RecordingError, read_recording
from sensetwin.learning.visualization.gallery import GALLERY_FILE, GALLERY_INDEX, PANEL_PART, outcome_of, trial_stem, write_gallery
from sensetwin.learning.visualization.video import CameraRecorder

from sensetwin.learning.video_cli.video_from_recording_reader import recording_path, reprojected_views, row_frames, video_views


MANIFEST_FILE = "video.json"
"""What the tool writes beside the videos: the recorder's own manifest, plus which recording they came from."""


def write_videos(source: Path, out: Path, *, views: list[str] | None = None, panel: bool = True,
                 fps: float | None = None, env: int = 0, lens_options: dict | None = None) -> dict:
    """Writes one video per camera view of a recording, plus a side-by-side one.

    Args:
        source: The ``.rrd`` to read, or the directory holding it.
        out: Directory to write the videos into; created if it does not exist.
        views: Which views to write, or ``None`` for every view the recording has colour frames for.
        panel: Whether to also write the views side by side.
        fps: Rate to stamp the videos with [Hz], or ``None`` for the recording's own control rate — which is what makes
            a video of N steps play at the speed the run ran.
        env: Which of the recorded environments the videos are of [-]. A recording that kept every world's frames holds
            several, and a video is of one.
        lens_options: Lens flags to view the frames through instead of the lens they were recorded through, as
            :func:`tools.lens_options.lens_from_options` takes them plus ``width``/``height``; ``None`` writes them as
            recorded.

    Returns:
        The manifest: the recorder's own, plus ``recording``, ``rows``, ``env`` and ``env_index``.

    Raises:
        RecordingError: If the path is not a recording, it has no colour frames, a named view is not one of its, the
            environment is not one it kept, or a re-projection was asked for of frames whose lens the recording does not
            state.
    """
    path = recording_path(Path(source))
    recording = read_recording(path)
    wanted = video_views(recording, views)
    if not 0 <= int(env) < recording.frame_envs:
        raise RecordingError(
            f"this recording holds {recording.frame_envs} environment(s)' frames, so there is no environment {env} to "
            f"write a video of"
        )
    targets = reprojected_views(recording, dict(lens_options or {})) if lens_options else {}
    out = Path(out)
    recorder = CameraRecorder(
        out,
        wanted,
        fps=float(fps if fps is not None else recording.fps),
        panel=panel,
    )
    for index in range(recording.rows):
        recorder.capture_frames(row_frames(recording, wanted, targets, index, int(env)))
    manifest = recorder.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST_FILE).write_text(
        json.dumps(
            {
                **manifest,
                "recording": str(path),
                "rows": recording.rows,
                "env": int(env),
                "envs": recording.frame_envs,
                "source_lenses": {
                    camera.view: camera.lens for camera in recording.schema.cameras if camera.lens is not None
                },
                "viewed_through": {view: target.to_dict() for view, target in targets.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def write_trial_videos(
    source: Path,
    out: Path,
    *,
    views: list[str] | None = None,
    panel: bool = True,
    fps: float | None = None,
    lens_options: dict | None = None,
    title: str | None = None,
) -> dict:
    """Writes one video per episode of a recording, named by the trial's seed and its outcome, and a gallery of them.

    Each episode is a **trial**: one seed, one layout, one episode (`runtime.trials`). The name it is written under comes
    from the episode's own closing line — the seed the runner recorded and whether the episode succeeded or ended early —
    so a video identifies the *layout* it shows and not the run that happened to write it. Two runs that reached seed
    1043 are two videos of the same world, and an evaluation's gallery can be opened beside its collection's.

    The frames are read one row at a time and appended, so a hundred-episode evaluation costs one frame of memory and not
    a hundred episodes' worth. Unlike the whole-run path there is no ``env``: every episode's own environment is the one
    its video is of, which is why the names carry the seed and the gallery carries the world.

    Args:
        source: The ``.rrd`` to read, or the directory holding it.
        out: Directory to write the videos and the gallery into; created if it does not exist.
        views: Which views to write, or ``None`` for every view the recording has colour frames for.
        panel: Whether to also write the views side by side, one panel per trial.
        fps: Rate to stamp the videos with [Hz], or ``None`` for the recording's own control rate.
        lens_options: Lens flags to view the frames through instead of the lens they were recorded through, as
            :func:`tools.lens_options.lens_from_options` takes them plus ``width``/``height``; ``None`` writes them as
            recorded.
        title: What the gallery is called, or ``None`` to name the run the recording says it is.

    Returns:
        The gallery index that was written (see :func:`visualization.gallery.write_gallery`), with the recording's path
        in it.

    Raises:
        RecordingError: If the path is not a recording, it has no colour frames, a named view is not one of its, it holds
            no episodes at all, or no episode of it ran in an environment it kept frames for — each naming the flag that
            would have made a video possible.
    """
    path = recording_path(Path(source))
    recording = read_recording(path)
    wanted = video_views(recording, views)
    if not recording.events:
        raise RecordingError(
            f"{path} holds no closed episode, so there is no trial to write a video of; a recording of a run that was "
            f"cut off mid-episode has rows and no episodes (docs/11-recording §5)"
        )
    targets = reprojected_views(recording, dict(lens_options or {})) if lens_options else {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rate = float(fps if fps is not None else recording.fps)
    entries: list[dict] = []
    skipped: list[int] = []
    unnamed = 0
    unflagged = 0
    for event in recording.events:
        seed = event.extra.get("seed")
        flagged = "terminated" in event.extra
        outcome = outcome_of(success=event.success, terminated=bool(event.extra.get("terminated", False)))
        stem = trial_stem(None if seed is None else int(seed), episode=event.index, outcome=outcome)
        axis = recording.frame_axis(event.env_id)
        if axis is None:
            skipped.append(event.index)
            continue
        unnamed += 1 if seed is None else 0
        unflagged += 0 if flagged else 1
        rows = recording.episode_rows(event)
        recorder = CameraRecorder(out, wanted, fps=rate, panel=panel, prefix=f"{stem}-")
        for index in range(rows.start, rows.stop):
            recorder.capture_frames(row_frames(recording, wanted, targets, index, axis))
        manifest = recorder.close()
        files = {view: entry["file"] for view, entry in manifest["files"].items()}
        sizes = {view: entry["bytes"] for view, entry in manifest["files"].items()}
        if manifest["panel"] is not None:
            files[PANEL_PART] = manifest["panel"]["file"]
            sizes[PANEL_PART] = manifest["panel"]["bytes"]
        entries.append(
            {
                "stem": stem,
                "outcome": outcome,
                "seed": None if seed is None else int(seed),
                "trial": event.extra.get("trial"),
                "episode": int(event.index),
                "env": int(event.env_id),
                "steps": int(event.length),
                "success": bool(event.success),
                "files": files,
                "bytes": sizes,
            }
        )
    if not entries:
        raise RecordingError(
            f"none of {path}'s {len(recording.events)} episode(s) ran in an environment it kept frames for: it kept "
            f"{recording.env_index}..{recording.env_index + recording.frame_envs - 1} and its episodes ran in "
            f"{sorted({event.env_id for event in recording.events})}. Record with `--video-env all` to keep every "
            f"world's frames, which is what gives every trial a video (docs/11-recording §4)"
        )
    index = write_gallery(
        out,
        entries,
        title=title or _trial_title(recording),
        note=_trial_note(recording, skipped=skipped, unnamed=unnamed, unflagged=unflagged),
        source=str(path),
    )
    print(
        f"[video] {len(entries)} trial(s) of {recording.rows} row(s) -> {len(wanted)} video(s) each at "
        f"{rate:.1f} fps, {index['counts']['success']} success, {index['counts']['failed']} failed, "
        f"{index['counts']['error']} error"
    )
    if skipped:
        print(
            f"[video] WARNING: {len(skipped)} episode(s) ran in a world this recording did not keep frames for, so they "
            f"have no video; `--video-env all` is what records every world",
            file=sys.stderr,
        )
    print(f"[video] gallery at {out / GALLERY_FILE} ({out / GALLERY_INDEX} is the same list as data)")
    return index


def _trial_title(recording) -> str:
    """Returns what a run's gallery is called: the run's own name, if the recording says it."""
    identity = dict(recording.identity)
    run = identity.get("run") or recording.path.parent.name
    return f"{identity.get('mode', 'run')} {recording.schema.task} — {run}"


def _trial_note(recording, *, skipped: list[int], unnamed: int, unflagged: int) -> str | None:
    """Returns what a gallery cannot show about itself, or ``None`` when there is nothing to say."""
    said = []
    if unnamed:
        said.append(
            f"{unnamed} of its episodes carry no seed, because they were recorded before a trial was a seed; those "
            f"videos are named by episode number instead"
        )
    if unflagged:
        said.append(
            f"{unflagged} of them carry no termination flag either, so an episode that ended early is not told apart "
            f"from one that used its whole horizon: everything that did not succeed reads as failed"
        )
    if skipped:
        said.append(
            f"{len(skipped)} episode(s) ran in a world this recording did not keep frames for "
            f"({recording.env_index}..{recording.env_index + recording.frame_envs - 1}), so they are not here"
        )
    return " ".join(f"{clause}." for clause in said) or None
