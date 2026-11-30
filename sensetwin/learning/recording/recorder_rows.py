"""Writing a step and the episodes that closed on it: the recorder's per-row half.

``RowsMixin`` holds the calls that put a control step in the file: one row per channel, the episode closings collected
until the step is left, and the values a row is read from. It is a sibling of ``recording/recorder.py`` because it is
the largest of the recorder's three subjects, and it reads the row sources ``recording/recorder_names`` states.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Sequence

import numpy as np

from sensetwin.learning.recording.recorder_names import ROW_SOURCES
from sensetwin.learning.recording.schema import EPISODE_EVENT, EPISODE_ROW, LAYOUT_POSE, ROLE_DIAGNOSTIC, ROLE_OBSERVATION, ROLE_SCENE, ROLE_SCENE_JOINT, TIMELINE_STEP, TIMELINE_TIME, ChannelSpec, EpisodeEvent, RecordingError

if TYPE_CHECKING:  # pragma: no cover - the export layer's step container, for its type only
    from sensetwin.learning.export.record import BatchStep


from sensetwin.learning.recording.schema_names import ROLE_SENSOR

class RowsMixin:
    def log_row(self, snapshot: BatchStep) -> int:
        """Writes one control step for every environment.

        Args:
            snapshot: The step's channels, laid out as :class:`export.record.BatchStep`.

        Returns:
            The step index the row was written at [-].

        Raises:
            RecordingError: If the recording is closed, the step carries a different number of environments than the
                run was opened for, or a channel is missing or at another width — each naming what disagrees.
        """
        self._check_open()
        self._check_sensed_complete()
        env_count = int(np.asarray(snapshot.env_ids).reshape(-1).size)
        if env_count != self.schema.num_envs:
            raise RecordingError(
                f"this recording holds {self.schema.num_envs} environment(s) per row and the step carries {env_count}"
            )
        blocks = tuple(getattr(snapshot, "observation_blocks", ()))
        if blocks != self._observation_blocks:
            raise RecordingError(
                f"the step's observation blocks are {[block.name for block in blocks]} where this recording's are "
                f"{[block.name for block in self._observation_blocks]}"
            )
        step = self._index
        self._flush_episodes()
        self._set_time(step)
        for channel in self.schema.channels:
            if channel.role in (ROLE_DIAGNOSTIC, ROLE_SENSOR):
                # An analysis' own channel is not part of a step's row: it is read from wherever the analysis reads it
                # and written by `log_diagnostics`, at this same step. Skipping it here is what keeps one row per
                # channel per step while letting the two calls happen in either order.
                continue
            self._stream.log(channel.path, self._rr.Scalars(self._values(channel, snapshot)))
        self._stream.log(EPISODE_ROW, self._rr.Scalars(self._row_in_episode.astype(np.float64)))
        self._row_in_episode += 1
        self._index += 1
        return step

    def log_episodes(self, events: Sequence[EpisodeEvent]) -> int:
        """Writes the episodes that closed on the step most recently logged.

        An episode ends on a row, not between rows, so this writes at that row's step and refuses an event that does
        not account for exactly the rows logged for its environment since that environment's previous episode. That
        count is what makes a dataset's actions line up with its states, so it is checked here rather than trusted.

        Callable once per closed episode or once for all of them: several closings at one step become **one row**, and
        the row is written when the step is left — by the next :meth:`log_row` or by :meth:`close` — because a step is
        one row and two rows at one step is a recording whose order is undecidable.

        Args:
            events: The episodes that closed, in the order they closed. An empty sequence writes nothing.

        Returns:
            The step the events were written at, or the last row's step; ``-1`` when nothing has been logged at all.

        Raises:
            RecordingError: If no row has been logged, an environment is not one of the run's, an episode's length
                disagrees with the rows logged for it, or an environment closes a second episode with no rows between.
        """
        self._check_open()
        events = tuple(events)
        if not events:
            return self._index - 1 if self._index else -1
        if self._index == 0:
            raise RecordingError("an episode cannot close before any row has been logged")
        # Two closings of one environment *at one step* is the error, and the set is built from the episodes that
        # closed at the step being written rather than from every episode the run has closed: an environment whose
        # episode ended early is reset and stepped again, so its *second* episode - with hundreds of rows between the
        # two - is the ordinary case in a wave that ends episodes on a failure term. Reading the run's whole history
        # here refused those runs outright, which is what a wave of a policy that knocks the object off the table is.
        closed = {event.env_id for event in self._episodes if event.step == self._index - 1}
        for event in events:
            if not 0 <= event.env_id < self.schema.num_envs:
                raise RecordingError(
                    f"episode {event.index} closed for environment {event.env_id}, which is not one of this run's "
                    f"{self.schema.num_envs}"
                )
            logged = int(self._row_in_episode[event.env_id])
            if event.length != logged:
                raise RecordingError(
                    f"episode {event.index} of environment {event.env_id} is {event.length} step(s) long and {logged} "
                    f"row(s) have been logged for it since the last episode ended; the recording and the episode "
                    f"disagree about which rows the episode is"
                )
            if event.env_id in closed:
                raise RecordingError(
                    f"environment {event.env_id} has already closed an episode with no rows logged since; an episode "
                    f"is a run of rows, so it cannot hold none"
                )
            closed.add(event.env_id)
        step = self._index - 1
        for event in events:
            resolved = EpisodeEvent(
                env_id=int(event.env_id),
                index=int(event.index),
                length=int(event.length),
                success=bool(event.success),
                extra=dict(event.extra),
                step=step,
            )
            self._row_in_episode[event.env_id] = 0
            self._episodes.append(resolved)
            self._pending.append(resolved)
        return step

    def discard(self, env_id: int) -> None:
        """Forgets the rows logged for an environment since its last episode.

        Used where an episode ends for a reason that makes its rows unusable — a settle window at a scene build, a
        reset between waves — so that those rows are claimed by no episode instead of being attributed to the next one.

        Args:
            env_id: Environment index.

        Raises:
            RecordingError: If the environment is not one of the run's, or the recording is closed.
        """
        self._check_open()
        if not 0 <= int(env_id) < self.schema.num_envs:
            raise RecordingError(f"environment {env_id} is not one of this run's {self.schema.num_envs}")
        self._row_in_episode[int(env_id)] = 0

    def _flush_episodes(self) -> None:
        """Writes the episode closings collected since the last row as one row, at the step they ended on.

        A step is one row, so two environments finishing at the same step are two entries in one row rather than two
        rows that a reader could not order. The flush happens where the step is *left*, which is why it runs before a
        new row sets the time and again at the close.
        """
        if not self._pending:
            return
        self._set_time(self._index - 1)
        self._stream.log(EPISODE_EVENT, self._rr.TextLog([json.dumps(event.to_dict()) for event in self._pending]))
        self._pending.clear()

    def _set_time(self, step: int) -> None:
        """Puts the stream at one control step's row.

        Args:
            step: Step index [-].
        """
        self._stream.set_time(TIMELINE_STEP, sequence=int(step))
        self._stream.set_time(TIMELINE_TIME, duration=float(step) / float(self.schema.fps))

    def _values(self, channel: ChannelSpec, snapshot: BatchStep) -> np.ndarray:
        """Returns one channel's ``(environments, width)`` values for a step, widened to float64.

        Args:
            channel: Which channel.
            snapshot: The step.

        Returns:
            The values.

        Raises:
            RecordingError: If the step does not carry the channel, or carries it at another width.
        """
        if channel.role == ROLE_DIAGNOSTIC:
            raise RecordingError(
                f"{channel.path} is a diagnostic and not part of a step's row; it is written by log_diagnostics, from "
                f"whatever the analysis reads"
            )
        if channel.role == ROLE_OBSERVATION:
            observed = getattr(snapshot, "observation", None)
            if observed is None:
                raise RecordingError(
                    f"channel {channel.path} records observation block {channel.name!r} and this step carries no "
                    f"observation"
                )
            offset = self._offsets[channel.name]
            values = np.asarray(observed)[:, offset : offset + channel.width]
        elif channel.role == ROLE_SCENE_JOINT:
            joints=getattr(snapshot,"scene_joint",None)
            if joints is None or channel.name not in joints:
                raise RecordingError(f"{channel.path} has no articulation joint state in this row")
            values=np.asarray(joints[channel.name])
        elif channel.role == ROLE_SCENE:
            # A body's pose is one entry of a mapping rather than one attribute of the step, because which bodies a
            # scene holds is a fact about the built scene and not a fixed arity the container could have a field per.
            poses = getattr(snapshot, "scene_pose", None)
            if poses is None:
                raise RecordingError(
                    f"channel {channel.path} records the pose of body {channel.name!r} and this step carries no scene "
                    f"poses; the recording was opened for a step that provides them"
                )
            if channel.name not in poses:
                raise RecordingError(
                    f"channel {channel.path} records body {channel.name!r} and this step carries {sorted(poses)}; a "
                    f"replay would draw the wrong scene from a step whose bodies are not the ones declared"
                )
            values = np.asarray(poses[channel.name])
        else:
            source = ROW_SOURCES[channel.path]
            values = getattr(snapshot, source, None)
            if values is None:
                raise RecordingError(
                    f"channel {channel.path} records {source!r} and this step carries none; the recording was opened "
                    f"for a step that provides it"
                )
            values = np.asarray(values)
            if channel.layout == LAYOUT_POSE:
                values = values.reshape(values.shape[0], -1)
        if values.ndim != 2 or values.shape[1] != channel.width:
            raise RecordingError(
                f"channel {channel.path} is {channel.width} column(s) wide and this step carries {tuple(values.shape)}"
            )
        return values.astype(np.float64)
