"""A recording into episodes: the projection that turns a run into a training dataset.

A recording is the archive (`docs/11-recording`) and a dataset is one *reading* of it — through a space, a
representation and a file format, the three independent layers `docs/10-export` is built around. This module is the
join between the two: it takes what :mod:`recording.reader` read back and hands the export layer the episodes it has
always taken, so nothing below this line knows a recording exists.

**An episode's rows are the rows it counted.** The closing line names the environment, the length and the step it
ended on, which fixes the rows as the `length` rows up to and including that one — and the recording's own
``episodes/row`` column says, for every row, which index within its episode it is. Both are checked against each other
rather than one being trusted: a length that does not line up with the column would put another episode's rows at the
start of this one, which is a dataset whose actions belong to somebody else's states and which nothing downstream can
see. Rows no episode claims — the settle window at a scene build, a buffer discarded between waves, a run cut off
mid-episode — are **dropped and counted**, not silently attributed to the nearest episode.

**Provenance is merged, in three layers.** The recording's own identity document (the run's `RunInfo`), then whatever
the caller passes, then this module's own facts about the file: the recording's name, its row count, the number of
episodes and how many environment-rows no episode claimed. A dataset says what it was made from without anybody
remembering to say it.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from sensetwin.learning.export.dataset import Dataset, build_dataset
from sensetwin.learning.export.episode import Episode, ExportError, ObservationBlock, RobotSpec
from sensetwin.learning.export.representations import ActionRepresentation
from sensetwin.learning.export.spaces import ActionSpace
from sensetwin.learning.recording.reader import Recording, read_recording
from sensetwin.learning.recording.schema import ACTION_GRIPPER, ACTION_JOINT, ACTION_POSE, ROLE_OBSERVATION, STATE_GRIPPER, STATE_JOINT, STATE_POSE, EpisodeEvent, RecordingError, RunSchema

__all__ = ["dataset_from_recording", "dataset_of", "episodes_from_recording", "episodes_of", "observation_blocks"]


def observation_blocks(schema: RunSchema) -> tuple[ObservationBlock, ...]:
    """Returns the observation vocabulary a recording's schema declares, one block per term.

    Args:
        schema: The recording's schema.

    Returns:
        The blocks, in the order the columns travel.

    Raises:
        ExportError: If an observation channel names no channels, which is an observation nobody could address.
    """
    blocks: list[ObservationBlock] = []
    for channel in schema.channels:
        if channel.role != ROLE_OBSERVATION:
            continue
        if not channel.names:
            raise ExportError(
                f"recording[{channel.path}]",
                f"is an observation channel with no channel names, so a dataset built from it would have "
                f"{channel.width} column(s) nobody could name",
            )
        blocks.append(ObservationBlock(name=channel.name, channels=tuple(channel.names)))
    return tuple(blocks)


def episodes_of(
    recording: Recording,
    *,
    videos: bool = False,
    successful_only: bool = False,
    limit: int | None = None,
) -> tuple[Episode, ...]:
    """Returns the episodes a recording holds, as the export layer's own container.

    **A selection is made before anything is materialised.** ``successful_only`` and ``limit`` choose among the closing
    lines first and the chosen episodes are built afterwards, which is what keeps a selection cheap: an episode's frames
    are the expensive part of reading a recording, so a dataset of the first fifty successful episodes of a sixty-four
    episode wave never holds the fourteen it is not made of.

    Args:
        recording: What :func:`recording.read_recording` returned.
        videos: Whether to attach the camera frames each episode's own environment was recorded in. A recording holds
            one world's frames unless it was asked for all of them, so this **refuses** rather than returning an episode
            without pictures that the caller thinks has them.
        successful_only: Whether to keep only the episodes whose task predicate latched. A demonstration that missed the
            goal shows a model how to miss it, so a training set is usually the successful half of a wave.
        limit: Keep at most this many of the selected episodes, in the order they closed, or ``None`` for every one.

    Returns:
        The episodes, in the order they closed — which is the order their indices were assigned in.

    Raises:
        ExportError: If an episode's length does not account for the rows its environment holds, if an episode's own row
            column disagrees with that, if the indices are not strictly increasing, if frames were asked for and the
            episode's environment is not one the recording kept — each naming the episode — or if a selection is active
            and it kept nothing.
    """
    if limit is not None and int(limit) < 1:
        raise ExportError("limit", f"a selection keeps at least one episode; got {limit}")
    events = tuple(recording.events)
    if successful_only:
        events = tuple(event for event in events if event.success)
    if limit is not None:
        events = events[: int(limit)]
    if not events and (successful_only or limit is not None):
        # A selection that kept nothing is a refusal and not an empty dataset: `build_dataset` would say "a dataset needs
        # at least one episode", which is true of an empty recording too and says nothing about what was asked for.
        raise ExportError(
            "selection",
            f"the recording holds {len(recording.events)} episode(s) and none of them survived "
            f"successful_only={successful_only}, limit={limit}",
        )
    robot = recording.schema.robot_spec
    blocks = observation_blocks(recording.schema)
    episodes: list[Episode] = []
    previous = -1
    for event in events:
        if event.index <= previous:
            raise ExportError(
                f"episode[{event.index}]",
                f"comes after episode {previous} in the recording, so the episodes are not in index order and a dataset "
                f"built from them would number its rows wrongly",
            )
        previous = event.index
        try:
            # The rows an episode holds are the rows it counted, and that arithmetic is the recording's own
            # (`recording.reader.Recording.episode_rows`): one place knows it, and the check below is what makes it a
            # claim about this file rather than about the closing line.
            rows = recording.episode_rows(event)
        except RecordingError as exc:
            raise ExportError(f"episode[{event.index}]", str(exc)) from None
        _check_rows(event, recording.row_index, rows)
        episodes.append(
            _episode(recording, event, rows, robot, blocks, videos=videos)
        )
    return tuple(episodes)


def episodes_from_recording(
    path: str | Path, *, videos: bool = False, successful_only: bool = False, limit: int | None = None
) -> tuple[Episode, ...]:
    """Reads a recording and returns the episodes it holds.

    Args:
        path: The ``.rrd`` to read, or the run directory holding it.
        videos: Whether to attach each episode's own environment's camera frames.
        successful_only: Whether to keep only the episodes whose task predicate latched.
        limit: Keep at most this many of the selected episodes, in the order they closed.

    Returns:
        The episodes, in the order they closed.
    """
    return episodes_of(read_recording(path), videos=videos, successful_only=successful_only, limit=limit)


def dataset_of(
    recording: Recording,
    space: ActionSpace,
    representation: ActionRepresentation,
    *,
    chunk_size: int = 1,
    source: Mapping[str, Any] | None = None,
    videos: bool = False,
    successful_only: bool = False,
    limit: int | None = None,
) -> Dataset:
    """Builds one dataset from a recording that has already been read.

    Args:
        recording: What :func:`recording.read_recording` returned.
        space: Coordinate space to code the episodes in.
        representation: How each action is anchored.
        chunk_size: Chunk length for ``relative`` [control steps].
        source: Provenance to add to the recording's own identity.
        videos: Whether to carry the camera frames. Only a format that can hold images writes them
            (`export.writers.DatasetWriter.carries_videos`), so this is a decision the caller makes once per format.
        successful_only: Whether to keep only the episodes whose task predicate latched.
        limit: Keep at most this many of the selected episodes, in the order they closed.

    Returns:
        The dataset, with its round-trip residual measured by :func:`export.dataset.build_dataset`.
    """
    episodes = episodes_of(recording, videos=videos, successful_only=successful_only, limit=limit)
    robot = recording.schema.robot_spec
    claimed = int(sum(event.length for event in recording.events))
    return build_dataset(
        episodes,
        robot,
        space,
        representation,
        chunk_size=chunk_size,
        source={
            **dict(recording.identity),
            **dict(source or {}),
            "recording": recording.path.name,
            "rows": recording.rows,
            "episodes": len(episodes),
            # Which episodes of the recording this dataset is made of, and what the recording held: a dataset of the
            # first fifty successful episodes of a sixty-four episode wave says so, because "50 episodes" alone does not
            # tell a reader whether the wave was a fifty episode one or a sixty-four episode one it was filtered from.
            "selection": {
                "successful_only": bool(successful_only),
                "limit": None if limit is None else int(limit),
                "recorded": len(recording.events),
                "kept": len(episodes),
            },
            "orphan_rows": int(recording.rows * recording.num_envs - claimed),
        },
    )


def dataset_from_recording(
    path: str | Path,
    space: ActionSpace,
    representation: ActionRepresentation,
    *,
    chunk_size: int = 1,
    source: Mapping[str, Any] | None = None,
    videos: bool = False,
    successful_only: bool = False,
    limit: int | None = None,
) -> Dataset:
    """Reads a recording and builds one dataset out of it.

    The one call a conversion tool needs. A caller building several combinations from one file should read it once and
    use :func:`dataset_of` per combination, because reading a recording is the expensive half.

    Args:
        path: The ``.rrd`` to read, or the run directory holding it.
        space: Coordinate space to code the episodes in.
        representation: How each action is anchored.
        chunk_size: Chunk length for ``relative`` [control steps].
        source: Provenance to add to the recording's own identity.
        videos: Whether to carry the camera frames.
        successful_only: Whether to keep only the episodes whose task predicate latched.
        limit: Keep at most this many of the selected episodes, in the order they closed.

    Returns:
        The dataset.
    """
    return dataset_of(
        read_recording(path),
        space,
        representation,
        chunk_size=chunk_size,
        source=source,
        videos=videos,
        successful_only=successful_only,
        limit=limit,
    )


def _check_rows(event: EpisodeEvent, within: np.ndarray | None, rows: slice) -> None:
    """Checks an episode's rows are the rows it says they are.

    Args:
        event: The episode's closing line.
        within: ``(rows, environments, 1)`` index-within-episode column, or ``None`` when it was not recorded.
        rows: The rows the closing line implies.

    Raises:
        ExportError: If the row column disagrees with the length, which means the two halves of the recording do not
            describe the same episode.
    """
    if within is None:
        return
    recorded = np.asarray(within[rows, event.env_id, 0], dtype=np.int64)
    expected = np.arange(event.length, dtype=np.int64)
    if not np.array_equal(recorded, expected):
        raise ExportError(
            f"episode[{event.index}]",
            f"is {event.length} step(s) long and the rows it claims count {recorded[:8].tolist()}... within their own "
            f"episode(s) rather than 0..{event.length - 1}; the recording's two halves disagree about which rows this "
            f"episode is",
        )


def _episode(
    recording: Recording,
    event: EpisodeEvent,
    rows: slice,
    robot: RobotSpec,
    blocks: Sequence[ObservationBlock],
    *,
    videos: bool = False,
) -> Episode:
    """Builds one episode from a recording's rows.

    Args:
        recording: The recording.
        event: The episode's closing line.
        rows: The rows the episode holds.
        robot: The robot the rows were read from.
        blocks: The observation vocabulary.
        videos: Whether to attach the episode's own environment's frames.

    Returns:
        The episode.

    Raises:
        ExportError: If frames were asked for and the recording does not hold them for this episode's environment.
    """

    def take(path: str) -> np.ndarray:
        """Returns one channel's values for this episode and environment, as float32."""
        return np.ascontiguousarray(np.asarray(recording.channel(path)[rows, event.env_id, :], dtype=np.float32))

    ee_state = None
    ee_action = None
    if STATE_POSE in recording.channels:
        ee_state = take(STATE_POSE).reshape(event.length, robot.num_arms, 7)
    if ACTION_POSE in recording.channels:
        ee_action = take(ACTION_POSE).reshape(event.length, robot.num_arms, 7)
    observation = None
    if blocks:
        observation = np.ascontiguousarray(
            np.concatenate([take(f"observation/{block.name}") for block in blocks], axis=1)
        )
    return Episode(
        index=int(event.index),
        arm_count=robot.num_arms,
        state_joint=take(STATE_JOINT),
        state_gripper=take(STATE_GRIPPER),
        action_joint=take(ACTION_JOINT),
        action_gripper=take(ACTION_GRIPPER),
        fps=float(recording.fps),
        ee_state=ee_state,
        ee_action=ee_action,
        observation=observation,
        observation_blocks=tuple(blocks) if blocks else (),
        video=_frames_for(recording, event, rows) if videos else None,
        task=str(recording.schema.task),
        success=bool(event.success),
        extra=dict(event.extra),
        sensed=_sensed_for(recording, event, rows),
    )


def _frames_for(recording: Recording, event: EpisodeEvent, rows: slice) -> dict[str, np.ndarray]:
    """Returns one episode's camera frames, one entry per view of the recorded environment.

    A dataset's episodes come from **every** environment and a recording keeps one world's frames unless it was asked
    for all of them (`docs/11-recording` §4), so this is where the two meet: an episode whose environment was not
    recorded has no video, and a dataset whose episodes disagree about that is one a format cannot write. The refusal is
    here rather than in a writer because this is the only place that knows *why* the frames are missing.

    Args:
        recording: The recording.
        event: The episode's closing line.
        rows: The rows the episode holds.

    Returns:
        View name to ``(T, height, width, 3)`` uint8 frames.

    Raises:
        ExportError: If the recording has no colour frames for this episode's environment.
    """
    axis = recording.frame_axis(event.env_id)
    if axis is None:
        raise ExportError(
            f"episode[{event.index}].video",
            f"ran in environment {event.env_id} and this recording kept {recording.frame_envs} environment(s)' frames "
            f"({recording.env_index}..{recording.env_index + recording.frame_envs - 1}), so there is no picture of it; a "
            f"dataset carries a video per episode, which is what `--video-env all` records (docs/11-recording §4)",
        )
    return {
        view: np.stack([recording.frame(view, row, axis) for row in range(rows.start, rows.stop)])
        for view in recording.views
    }


def _sensed_for(recording, event, rows):
    from sensetwin.learning.export.sensors import SensorSeries
    from sensetwin.learning.recording.recorder_sensed import sensed_path
    result = {}
    for key, spec in recording.schema.sensors.items():
        values = recording.channel(sensed_path(key, "values"))[rows, event.env_id]
        timing = recording.channel(sensed_path(key, "timing"))[rows, event.env_id]
        pose = recording.channel(sensed_path(key, "pose"))[rows, event.env_id]
        result[key] = SensorSeries(
            values.reshape(event.length, *spec["shape"]).astype(spec["dtype"]),
            timing.copy(), pose.copy(), dict(spec))
    return result
