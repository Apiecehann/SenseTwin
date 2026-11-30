"""One recording read as trials: their tool paths, their rows, and which of them a run asked for.

The reading half of `tools/track_from_recording.py`, kept apart from the drawing: a reader asking "where did the hand
go" reads this file and a reader asking "what did the picture look like" reads another. Nothing here touches a pixel.
"""

from __future__ import annotations

import argparse

import numpy as np

from export.rotations import quat_to_matrix
from recording import RecordingError
from recording.schema import STATE_POSE, EpisodeEvent
from visualization.gallery import outcome_of
from visualization.track import ToolPath, TrackError


POSE_WIDTH: int = 7
"""Columns one arm's tool pose occupies [-]: three of position, then the `xyzw` quaternion (`docs/11-recording` §2)."""

TOOL_AXIS: int = 2
"""Which column of the tool's rotation matrix the orientation tick is drawn along [-]. The local `+z`: the approach
axis, which is what a grasp is read from, and the axis the wrist camera looks down."""


def _epoch(event: EpisodeEvent) -> bool:
    """Returns whether a termination term ended an episode before its horizon, as the recording states it."""
    return bool(event.extra.get("terminated", False))


def trial_track(recording, event: EpisodeEvent, *, env: int, arm: int = 0) -> tuple[ToolPath, np.ndarray]:
    """Returns one trial's tool path and the rotations it was built from.

    The rotations come back beside the path because they are needed again: a tick is one direction per point, and a
    camera mounted on the tool needs the whole frame of the row it is placed at. Both are read from the same rows in the
    same call, so a still and the trail on it cannot be two different runs of the arithmetic.

    Args:
        recording: The recording.
        event: The episode whose rows are the trial.
        env: Which environment's trial to read [-].
        arm: Which arm's pose block to read [-].

    Returns:
        ``(path, rotations)``: the path, and ``(T, 3, 3)`` body-to-world rotations.

    Raises:
        RecordingError: If the recording holds no tool poses, naming what a run has to ask for to write them.
        TrackError: If ``arm`` is not one of the arms the recording holds.
    """
    if STATE_POSE not in recording.channels:
        raise RecordingError(
            f"{recording.path.name} holds no tool poses, so there is no path to draw: a run writes {STATE_POSE!r} only "
            f"when its export asks for forward kinematics, which is `python tools/run_task.py ... --export hdf5 "
            f"--export-space ee` (docs/10-export §3). Its channels are {sorted(recording.channels)}"
        )
    rows = recording.episode_rows(event)
    poses = recording.channel(STATE_POSE)[rows, int(env), :]
    arms = poses.shape[1] // POSE_WIDTH
    if not 0 <= int(arm) < arms:
        raise TrackError(f"this recording holds {arms} arm(s) of tool poses and --arm {arm} is not one of them")
    block = poses.reshape(len(poses), arms, POSE_WIDTH)[:, int(arm), :]
    rotations = quat_to_matrix(block[:, 3:])
    steps = recording.steps[rows]
    # A trial's own clock, not the run's: what a path is compared with is another trial of the same task.
    times = (steps - steps[0]) / float(recording.fps) if recording.fps > 0.0 else None
    path = ToolPath(positions=block[:, :3], axes=rotations[:, :, TOOL_AXIS], steps=steps, times=times)
    return path, rotations


def trial_path(recording, event: EpisodeEvent, *, env: int, arm: int = 0) -> ToolPath:
    """Returns one trial's tool path; see :func:`trial_track` for the rotations beside it."""
    return trial_track(recording, event, env=env, arm=arm)[0]


def stills_rows(recording, event: EpisodeEvent, *, steps: int, step: int | None) -> list[int]:
    """Returns the row indices a trial's stills are drawn at.

    Args:
        recording: The recording.
        event: The episode.
        steps: How many rows, spread evenly through the trial [-].
        step: One exact control step, or ``None`` for the spread.

    Returns:
        The row indices, in order and without repeats.

    Raises:
        TrackError: If the control step names a row that is not one of this trial's.
    """
    span = recording.episode_rows(event)
    rows = list(range(span.start, span.stop))
    if step is not None:
        row = recording.row_of(step)
        if row not in rows:
            raise TrackError(
                f"control step {step} is not one of the rows of the trial this tool was asked for, whose steps are "
                f"{int(recording.steps[span.start])}..{int(recording.steps[span.stop - 1])}"
            )
        return [row]
    count = max(1, int(steps))
    if count >= len(rows):
        return rows
    # Evenly spaced including both ends, so the first and the last row of a trial appear at any `--steps` however long
    # the trial is.
    picked = np.linspace(0, len(rows) - 1, count).round().astype(int)
    return sorted({rows[int(index)] for index in picked})


def _frame_axis(recording, env: int) -> int:
    """Returns which of the recording's environment axes holds one world's frames.

    Raises:
        TrackError: If the recording kept no frames of that world, which is a picture that does not exist rather than a
            picture of somebody else's world.
    """
    axis = recording.frame_axis(env)
    if axis is None:
        raise TrackError(
            f"this recording kept no frames of environment {env} — it kept "
            f"{recording.env_index}..{recording.env_index + recording.frame_envs - 1} — so the path cannot be drawn on "
            f"its picture. A recording keeps one world's frames unless the run was asked for every one "
            f"(docs/11-recording §4)"
        )
    return int(axis)


def _trials_of(recording, env: int, args: argparse.Namespace) -> list[tuple[int, EpisodeEvent]]:
    """Returns the trials to draw, as ``(environment, episode)`` pairs in the order they closed.

    A **trial is a world's episode**, so ``--all`` is every world's — a collection of four worlds that ran one episode
    each is four trials and not one, which is the same reading ``tools/video_from_recording.py --per-episode`` gives a
    recording and the reason the two tools can be pointed at one run and agree on what its trials are. ``--seed``
    searches every world, because a seed identifies a layout wherever it ran; ``--trial`` is an index *within* one
    world, so it needs ``--env`` beside it to mean anything.

    Args:
        recording: The recording.
        env: Which environment's trials to take when the caller did not ask for every one.
        args: The parsed command line: ``--seed``, ``--trial`` and ``--all``.

    Returns:
        The trials.

    Raises:
        TrackError: If the world has no episode, or a name matches none of them.
    """
    if args.all:
        trials = [(index, event) for index in range(recording.num_envs) for event in recording.episodes_of(index)]
        if not trials:
            raise TrackError(f"this recording holds {recording.num_envs} environment(s) and none of them has an episode")
        return trials
    episodes = recording.episodes_of(env)
    if not episodes:
        raise TrackError(
            f"environment {env} of this recording has no episode, so there is no trial to draw; its episodes ran in "
            f"{sorted({event.env_id for event in recording.events})}"
        )
    if args.seed is not None:
        found = [
            (index, event)
            for index in range(recording.num_envs)
            for event in recording.episodes_of(index)
            if event.extra.get("seed") == args.seed
        ]
        if not found:
            raise TrackError(
                f"this recording has no trial at seed {args.seed}; it has "
                f"{[event.extra.get('seed') for event in recording.events]}, and a recording written before a trial was "
                f"a seed carries none (see `--list`)"
            )
        return found
    if args.trial is not None:
        if not 0 <= args.trial < len(episodes):
            raise TrackError(
                f"environment {env} has {len(episodes)} trial(s) and --trial {args.trial} is not one of them"
            )
        return [(env, episodes[args.trial])]
    return [(env, episodes[0])]


def _list_trials(recording, env: int) -> None:
    """Prints the trials one environment holds, which is what makes a seed a name a person can type."""
    print(
        f"[track] {recording.path.name}: {recording.rows} row(s), {recording.num_envs} environment(s), "
        f"{recording.fps:.1f} fps, views {list(recording.views)}, "
        f"{'tool poses' if STATE_POSE in recording.channels else 'NO tool poses'}"
    )
    for index, event in enumerate(recording.episodes_of(env)):
        span = recording.episode_rows(event)
        seed = event.extra.get("seed")
        print(
            f"[track]   trial {index}: {'seed ' + str(seed) if seed is not None else 'no seed'}, "
            f"{outcome_of(success=bool(event.success), terminated=_epoch(event))}, {event.length} row(s), "
            f"steps {int(recording.steps[span.start])}..{int(recording.steps[span.stop - 1])}"
        )
