"""The three layers composed: one dataset, in one file format, from episodes that were recorded in one space.

This is where the layers meet and where the *combinations* become concrete. A dataset is
``(episodes, space, representation)`` - the file format is chosen at the moment of writing and does not reach into
any of the three - and the same episodes therefore produce HDF5, LeRobot and Zarr copies of the same numbers.

The one thing this layer does beyond gluing is **measure its own round trip**. Every dataset is decoded back with
:func:`export.representations.decode` as it is built, and the largest residual is written into its metadata:

* for a position or command channel, the largest absolute difference, in the channel's own unit [rad, m, or a bare
  command number];
* for an orientation channel, the largest angle between the decoded and the recorded rotation [rad], because a
  quaternion and its negation are the same orientation and a component-wise difference would report a 2*pi* error for
  a dataset that is exact.

A number that travels with the data is worth more than a claim in a document: a relative dataset's residual is
float32 rounding at the last bit, and a delta dataset's grows with the episode length, so the field is what tells a
reader which of the two they are holding.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from sensetwin.learning.export.episode import Episode, ExportError, RobotSpec
from sensetwin.learning.export.representations import ActionRepresentation, CodedActions, code, decode
from sensetwin.learning.export.rotations import quat_to_matrix
from sensetwin.learning.export.spaces import ActionSpace, ChannelKind, ChannelLayout, Channels, build_channels

__all__ = ["Dataset", "Row", "build_dataset"]


@dataclass(frozen=True, slots=True)
class Row:
    """One episode as a writer stores it.

    Attributes:
        index: Episode index [-].
        state: ``(T, D_state)`` float32 observation.
        action: ``(T, D_action)`` float32 coded action.
        timestamp: ``(T,)`` float64 seconds from the episode's start.
        success: Whether the task's own predicate latched.
        task: Task description.
        length: Number of control steps [-].
        extra: Anything else worth keeping per episode, JSON-serializable.
        video: View name to ``(T, H, W, 3)`` uint8 frames, or ``None`` for an episode with no picture. Only a format
            that can carry images takes one (`export.writers`), and the two that cannot say so rather than dropping them
            quietly.
    """

    index: int
    state: np.ndarray
    action: np.ndarray
    timestamp: np.ndarray
    success: bool
    task: str
    length: int
    extra: Mapping[str, Any] = field(default_factory=dict)
    video: Mapping[str, np.ndarray] | None = None
    sensed: Mapping[str, Any] = field(default_factory=dict)

    def to_meta(self) -> dict[str, Any]:
        """Returns the single-valued facts about this row, as a JSON-serializable dictionary."""
        return {
            "index": self.index,
            "length": self.length,
            "success": bool(self.success),
            "task": self.task,
            **dict(self.extra),
        }


@dataclass(frozen=True, slots=True)
class Dataset:
    """Episodes coded in one space and one representation, ready for any writer.

    Attributes:
        robot: The robot the episodes came from.
        space: Coordinate space the channels are in.
        representation: How the actions are anchored.
        chunk_size: Chunk length the coding used [steps].
        rows: One :class:`Row` per episode, in order.
        state_layout: The observation's channel vocabulary.
        action_layout: The **coded** action's channel vocabulary.
        fps: Control rate [Hz]; a dataset has one, and it is refused if the episodes disagree.
        tasks: Distinct task descriptions, in first-seen order - the order a LeRobot ``tasks.jsonl`` uses.
        reconstruction: The measured round trip, per unit; see the module docstring.
        source: Free-form provenance, e.g. the run directory the episodes were recorded in.
    """

    robot: RobotSpec
    space: ActionSpace
    representation: ActionRepresentation
    chunk_size: int
    rows: tuple[Row, ...]
    state_layout: ChannelLayout
    action_layout: ChannelLayout
    fps: float
    tasks: tuple[str, ...]
    reconstruction: Mapping[str, float]
    source: Mapping[str, Any] = field(default_factory=dict)

    @property
    def num_episodes(self) -> int:
        """Number of episodes [-]. """
        return len(self.rows)

    @property
    def num_frames(self) -> int:
        """Total control steps across all episodes [-]. """
        return int(sum(row.length for row in self.rows))

    @property
    def state_dim(self) -> int:
        """Observation dimension [-]. """
        return self.state_layout.dimension

    @property
    def action_dim(self) -> int:
        """Coded action dimension [-]. """
        return self.action_layout.dimension

    @property
    def video_layout(self) -> dict[str, tuple[int, int]]:
        """View name to its frame size as ``(height, width)``, over the episodes that carry pictures.

        Empty for a dataset of numbers, which is the ordinary case. A dataset is one shape for every episode - a format
        writes one video per view - so the views are the ones the *first* episode with a video carries, and a later
        episode whose views or sizes differ is refused by the writer rather than written into a directory that lies.
        """
        for row in self.rows:
            if row.video:
                return {
                    view: (int(np.asarray(frames).shape[1]), int(np.asarray(frames).shape[2]))
                    for view, frames in row.video.items()
                }
        return {}

    @property
    def videos(self) -> tuple[str, ...]:
        """The views this dataset carries pictures of, in the order the first such episode names them."""
        return tuple(self.video_layout)

    @property
    def num_videos(self) -> int:
        """How many video files a format that carries images writes [-]: one per view per episode."""
        return len(self.videos) * len([row for row in self.rows if row.video])

    def without_videos(self) -> "Dataset":
        """Returns the same dataset with the pictures dropped.

        For a format that cannot carry images: the numbers are the dataset, the frames are a second artefact, and the
        copy that holds only the first says so in its own manifest rather than being refused - a collection records
        frames by default, and an HDF5 or Zarr copy of it is still a dataset.

        Returns:
            A dataset whose rows have no ``video``, sharing every array with this one.
        """
        if not self.videos:
            return self
        return replace(
            self,
            rows=tuple(replace(row, video=None) for row in self.rows),
        )

    def task_index(self, task: str) -> int:
        """Returns the integer index of a task description.

        Args:
            task: Task description.

        Returns:
            Its index in :attr:`tasks`.
        """
        return self.tasks.index(task)

    def to_dict(self) -> dict[str, Any]:
        """Returns the dataset's provenance as a JSON-serializable dictionary, without the data.

        Returns:
            The metadata a writer stores beside the arrays.
        """
        return {
            "robot": self.robot.to_dict(),
            "space": str(self.space),
            "representation": str(self.representation),
            "chunk_size": int(self.chunk_size),
            "fps": float(self.fps),
            "num_episodes": self.num_episodes,
            "num_frames": self.num_frames,
            "tasks": list(self.tasks),
            "state": self.state_layout.to_dict(),
            "action": self.action_layout.to_dict(),
            "reconstruction": {key: float(value) for key, value in self.reconstruction.items()},
            "source": dict(self.source),
            "videos": {
                view: {"shape": [size[0], size[1], 3], "fps": float(self.fps)}
                for view, size in self.video_layout.items()
            },
        }


def _block_error(name: str, original: np.ndarray, recovered: np.ndarray, kind: ChannelKind) -> tuple[str, float]:
    """Returns the residual of one decoded block, in the unit the block is measured in.

    Args:
        name: Block name, for the message.
        original: ``(T, w)`` recorded channels.
        recovered: ``(T, w)`` decoded channels.
        kind: What the block is.

    Returns:
        The unit label and the largest residual.

    Raises:
        ExportError: If a non-rotation block changes width under the round trip, which is a coding bug rather than an
            accuracy result.
    """
    if kind is ChannelKind.ROTATION:
        # A quaternion and its negation are one orientation, so the residual is an angle, not a difference, and this is
        # computed in float64 whatever the arrays hold. Both corrections are load-bearing, and each was measured as a
        # false positive before it was made: without the normalisation, an exactly recovered pair reads as an angle
        # because ``|q|^2`` of a float32 unit quaternion is one ulp below 1 (**6.905e-04 rad**); and without the
        # float64 cast, the normalisation itself is done in float32 and leaves the *instrument's* rounding in the
        # answer - a stored quaternion of norm 1.00000038 reads as **9.766e-04 rad** against itself.
        original = np.asarray(original, dtype=np.float64)
        recovered = np.asarray(recovered, dtype=np.float64)
        left = original / np.linalg.norm(original, axis=-1, keepdims=True).clip(min=1e-12)
        right = recovered / np.linalg.norm(recovered, axis=-1, keepdims=True).clip(min=1e-12)
        cosine = np.abs(np.sum(left * right, axis=-1)).clip(0.0, 1.0)
        return "rad", float(2.0 * np.arccos(cosine).max())
    if original.shape != recovered.shape:
        raise ExportError(
            f"reconstruction[{name}]",
            f"coded to {recovered.shape} where the recorded block is {original.shape}",
        )
    return "abs", float(np.abs(original - recovered).max())


def build_dataset(
    episodes: Sequence[Episode],
    robot: RobotSpec,
    space: ActionSpace,
    representation: ActionRepresentation,
    *,
    chunk_size: int = 1,
    source: Mapping[str, Any] | None = None,
) -> Dataset:
    """Builds one dataset: every episode coded in one space and one representation.

    Args:
        episodes: The episodes, in the order they should appear.
        robot: The robot they came from.
        space: Coordinate space.
        representation: Action representation.
        chunk_size: Chunk length for ``relative`` [steps].
        source: Free-form provenance stored in the metadata.

    Returns:
        The dataset, with its round-trip residual measured.

    Raises:
        ExportError: If there are no episodes, or they do not share one control rate.
    """
    if not episodes:
        raise ExportError("episodes", "a dataset needs at least one episode")
    rates = sorted({float(episode.fps) for episode in episodes})
    if len(rates) != 1:
        raise ExportError(
            "fps",
            f"the episodes are at {rates} Hz; one dataset has one control rate, so split the export by rate",
        )

    rows: list[Row] = []
    tasks: list[str] = []
    errors: dict[str, float] = {}
    state_layout: ChannelLayout | None = None
    coded_layout: ChannelLayout | None = None
    for episode in episodes:
        channels: Channels = build_channels(episode, space, robot)
        coded: CodedActions = code(channels, representation, chunk_size)
        recovered = decode(coded, channels)
        for block in channels.action_layout.blocks:
            start, stop = block.offset, block.offset + block.width
            unit, value = _block_error(
                block.name, channels.action[:, start:stop], recovered[:, start:stop], block.kind
            )
            key = f"{block.name}:{unit}"
            errors[key] = max(errors.get(key, 0.0), value)

        if state_layout is None:
            state_layout, coded_layout = channels.state_layout, coded.layout
        elif channels.state_layout != state_layout or coded.layout != coded_layout:
            raise ExportError(
                f"episode[{episode.index}]",
                "has a different channel layout from the first episode, which one dataset cannot hold",
            )
        if episode.task not in tasks:
            tasks.append(episode.task)
        rows.append(
            Row(
                index=episode.index,
                state=channels.state,
                action=coded.action,
                timestamp=(np.arange(episode.length, dtype=np.float64) / float(episode.fps)),
                success=bool(episode.success),
                task=episode.task,
                length=episode.length,
                extra=dict(episode.extra),
                sensed=dict(episode.sensed),
                video=(
                    {view: np.ascontiguousarray(frames) for view, frames in episode.video.items()}
                    if episode.video
                    else None
                ),
            )
        )

    assert state_layout is not None and coded_layout is not None
    return Dataset(
        robot=robot,
        space=space,
        representation=representation,
        chunk_size=int(chunk_size),
        rows=tuple(rows),
        state_layout=state_layout,
        action_layout=coded_layout,
        fps=rates[0],
        tasks=tuple(tasks),
        reconstruction=errors,
        source=dict(source or {}),
    )
