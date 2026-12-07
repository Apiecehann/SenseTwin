"""Writing a run into one recording.

One :class:`RunRecorder` is one ``.rrd`` and one run. Every control step writes one row per channel
(:mod:`recording.schema` says which), the camera frames of one chosen environment are written beside them, and an
episode's closing is written as a line at the row it ended on. The recorder is the only writer, so a channel cannot be
logged at half a step's cadence without that being visible right here.

Three decisions, each made against a measured alternative:

* **Rerun's own stream, not the process-wide one.** ``rr.RecordingStream`` is constructed per recording rather than
  ``rr.init``'d globally, so two recorders in one process cannot interleave into one file, and a test can make one
  without a viewer, a server or a timeline left over from a previous test.
* **Flush and disconnect are the close.** An unflushed ``.rrd`` has no footer, and rerun then calls it a *legacy*
  format and cannot enumerate the recordings inside it — measured on this SDK, where a file written without a close is
  readable only by a whole-file scan. Closing is therefore explicit and idempotent, and the manifest is produced after
  it, so a manifest exists only for a file that is complete.
* **Frames are stored one of two ways, and the choice is the caller's.** JPEG-encoded costs 25.7 kB/step over 300
  frames of 480x270 and raw costs 391.1 kB/step, at the same cost to log (3.71 against 3.46 ms/step). JPEG is the
  default because a recording is usually something to watch; raw is there because a recording can also be an analysis'
  own input, where a frame one lossy hop away from the renderer is the wrong thing to measure. The choice is written
  into the schema, so a reader is told which it is holding instead of inferring it.
* **Everything crosses as float64.** Rerun's scalar component is a double, so a float32 joint angle widens exactly and
  a reader gets bit-identical numbers back; the episode log is JSON instead, which is where integers keep their type.

The step counter is the recorder's own: a channel's row *is* the step index, and every other call that logs at a step
— frames, episodes — reads that counter, so a caller cannot put a frame one step away from the state it belongs to.

**What lives where.** This file is the face: :class:`RunRecorder` is composed from the mixins its subjects live
in -- ``recording/recorder_names`` the constants, ``recording/recorder_rows`` a step's rows and its episodes,
``recording/recorder_frames`` the camera frames and ``recording/recorder_diagnostics`` an analysis' channels --
and every name that was importable from here before the split still is.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from sensetwin.learning.export.episode import ObservationBlock, RobotSpec
from sensetwin.learning.recording.schema import ACTION_GRIPPER, ACTION_JOINT, ACTION_POSE, ENCODING_JPEG, ENCODING_RAW, EPISODE_EVENT, EPISODE_ROW, FRAME_ENCODINGS, LAYOUT_POSE, RECORDING_SUFFIX, ROLE_DIAGNOSTIC, ROLE_OBSERVATION, ROLE_SCENE, RUN_IDENTITY, RUN_SCHEMA, RUN_SPEC, STATE_GRIPPER, STATE_JOINT, STATE_POSE, TIMELINE_STEP, TIMELINE_TIME, CameraSpec, ChannelSpec, EpisodeEvent, RecordingError, RunSchema, build_schema
from sensetwin.learning.recording.sdk import import_rerun
from sensetwin.learning.recording.recorder_diagnostics import DiagnosticsMixin
from sensetwin.learning.recording.recorder_frames import FramesMixin, _pair
from sensetwin.learning.recording.recorder_names import APPLICATION_ID, MAX_QUALITY, MIN_QUALITY, ROW_SOURCES
from sensetwin.learning.recording.recorder_rows import RowsMixin

if TYPE_CHECKING:  # pragma: no cover - the export layer's step container, for its type only
    from sensetwin.learning.export.record import BatchStep

__all__ = ["APPLICATION_ID", "MAX_QUALITY", "MIN_QUALITY", "ROW_SOURCES", "RunRecorder"]


from sensetwin.learning.recording.recorder_sensed import SensedMixin

class RunRecorder(RowsMixin, FramesMixin, DiagnosticsMixin, SensedMixin):
    """Records one run's control steps, camera frames and episodes into one ``.rrd``.

    Args:
        path: File to write. Its parent is created if it does not exist, and ``.rrd`` is appended when the name does
            not already end in it.
        robot: The robot the rows are read from; it decides the channel widths and names.
        fps: Control rate of the steps [Hz]. It is the ``sim_time`` timeline's rate and every episode's rate.
        num_envs: Environments each row carries [-].
        task: Task description written into the schema and into every episode.
        observation_blocks: What the recorded observation's columns are, one block per term. Empty logs no observation.
        cameras: View name to the data types recorded for it, e.g. ``{"wrist": ("rgb",)}``. Empty records no frames.
        lenses: View name to the lens its frames are drawn through, as ``LensModel.to_dict`` writes it. A view with no
            entry declares no lens. This is what makes a recording's pixels mean something later: a projection cannot be
            recovered from a picture, so a recording that does not state it cannot be reprojected.
        camera_isp: View name to the compact PPISP provenance declared by
            that camera. It records how the LDR RGB signal was formed without
            copying large controller weights into every schema.
        record_ee: Whether tool poses are logged, which decides whether the two pose channels exist.
        scene_bodies: Names of the scene's own bodies whose world pose is logged, one channel each — the robot and every
            rigid object of a built scene, in the order they are written. Empty logs none. These are what makes the
            recording replayable without its physics (`docs/learning/recording/README.md`).
        env_index: Which environment's camera frames are kept [-] — the diagnostic-scoped world and, when
            ``frame_envs`` is 1, the world in the pictures.
        frame_envs: How many environments' frames every row holds [-]. ``1`` writes one world's to
            ``cameras/<view>/image``; ``env_index + frame_envs`` cannot exceed the run's width, and more than one writes
            each world to its own entity, which is what a dataset needs to give every episode a video
            (``docs/learning/recording/README.md``).
        identity: Free-form JSON-serializable description of the run, logged once as static text.
        frame_encoding: How colour frames are stored, one of :data:`~recording.schema.FRAME_ENCODINGS`: ``jpeg``
            encodes each frame and writes 25.7 kB/step of a 480x270 view, ``raw`` writes the renderer's own bytes and
            391.1 kB/step. The choice is recorded in the schema.
        jpeg_quality: libjpeg quality for the camera frames [-]. Read only when the frames are JPEG.
        diagnostics: Channels an analysis attached, logged every step through :meth:`log_diagnostics`.

    Raises:
        RecordingError: If rerun is not importable, which names the package rather than failing on an attribute.
        ValueError: If a view name cannot be an entity path, the environment index is not one of the run's, the
            quality is outside libjpeg's range, or the encoding is not one of the two.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        robot: RobotSpec,
        fps: float,
        num_envs: int,
        task: str = "",
        observation_blocks: Sequence[ObservationBlock] = (),
        cameras: Mapping[str, Sequence[str]] | None = None,
        lenses: Mapping[str, Mapping[str, Any]] | None = None,
        camera_isp: Mapping[str, Mapping[str, Any]] | None = None,
        record_ee: bool = False,
        scene_bodies: Sequence[str] = (),
        scene_joints: Mapping[str, Sequence[str]] | None = None,
        env_index: int = 0,
        identity: Mapping[str, Any] | None = None,
        frame_encoding: str = ENCODING_JPEG,
        jpeg_quality: int = 90,
        diagnostics: Sequence[ChannelSpec] = (),
        frame_envs: int = 1,
        sensors: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if frame_encoding not in FRAME_ENCODINGS:
            raise ValueError(
                f"frame encoding {frame_encoding!r} is not one of {FRAME_ENCODINGS}; a recording stores its colour "
                f"frames one way, and the way is written into its schema"
            )
        self.schema: RunSchema = build_schema(
            robot,
            fps=fps,
            num_envs=num_envs,
            task=task,
            observation_blocks=observation_blocks,
            cameras=cameras,
            lenses=lenses,
            camera_isp=camera_isp,
            record_ee=record_ee,
            scene_bodies=scene_bodies,
            scene_joints=scene_joints,
            frame_encoding=frame_encoding,
            env_index=env_index,
            frame_envs=frame_envs,
            diagnostics=diagnostics,
            sensors=sensors,
        )
        self._observation_blocks: tuple[ObservationBlock, ...] = tuple(observation_blocks)
        self._offsets = {
            block.name: sum(other.width for other in self._observation_blocks[:index])
            for index, block in enumerate(self._observation_blocks)
        }
        if not MIN_QUALITY <= int(jpeg_quality) <= MAX_QUALITY:
            raise ValueError(f"JPEG quality {jpeg_quality} is outside {MIN_QUALITY}..{MAX_QUALITY}")
        self.env_index = int(env_index)
        self.encoding = str(frame_encoding)
        self.quality = int(jpeg_quality)
        self.path = Path(path)
        if self.path.suffix != RECORDING_SUFFIX:
            self.path = self.path.with_suffix(RECORDING_SUFFIX)
        self._index = 0
        self._sensed_step = -1
        self._frames = 0
        self._episodes: list[EpisodeEvent] = []
        self._pending: list[EpisodeEvent] = []
        self._row_in_episode = np.zeros(self.schema.num_envs, dtype=np.int64)
        self._closed = False
        self._manifest: dict[str, Any] = {}
        self._rr = import_rerun()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(identity or {})
        recording_id = payload.get("run_id") or self.path.parent.name or self.path.stem
        self._stream = self._rr.RecordingStream(APPLICATION_ID, recording_id=str(recording_id))
        self._stream.save(str(self.path))
        self._stream.log(RUN_SCHEMA, self._rr.TextDocument(json.dumps(self.schema.to_dict())), static=True)
        self._stream.log(RUN_IDENTITY, self._rr.TextDocument(json.dumps(payload)), static=True)

    # ------------------------------------------------------------------ properties

    @property
    def index(self) -> int:
        """Rows logged so far [-]: also the step index the next row will be written at."""
        return self._index

    @property
    def frames(self) -> int:
        """Camera frames written so far [-], one per view per step."""
        return self._frames

    @property
    def episodes(self) -> tuple[EpisodeEvent, ...]:
        """Episodes closed so far, in the order they closed."""
        return tuple(self._episodes)

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has run [-]. """
        return self._closed

    @property
    def channels(self) -> tuple[ChannelSpec, ...]:
        """Every per-step channel this recording carries, in the order it is logged."""
        return self.schema.channels

    # ------------------------------------------------------------------ writing

    def annotate(self, payload: Mapping[str, Any]) -> None:
        """Adds a static document describing the run, after the fact.

        For what cannot be known when the recorder is built: the task spec hash and the observation groups are facts
        about a *built environment*, and a dataset derived from a recording has to be able to state them or it will
        differ from the dataset the run itself wrote (`recording.schema.RUN_SPEC`).

        Args:
            payload: JSON-serializable description of the run.

        Raises:
            RecordingError: If the recording is closed.
        """
        self._check_open()
        self._stream.log(RUN_SPEC, self._rr.TextDocument(json.dumps(dict(payload))), static=True)

    def close(self) -> dict[str, Any]:
        """Finishes the recording and returns its manifest.

        Idempotent: a run's success path and its ``finally`` can both close, and the second call answers the manifest
        the first one measured rather than flushing a file that already has its footer.

        Returns:
            The manifest: file, bytes, rows, frames, episodes, and what the schema says the file holds.

        Raises:
            RecordingError: If the file was not written.
        """
        if self._closed:
            return dict(self._manifest)
        self._check_sensed_complete()
        self._closed = True
        self._flush_episodes()
        self._stream.flush()
        self._stream.disconnect()
        if not self.path.exists():
            raise RecordingError(f"the recording at {self.path} was closed but no file was written")
        claimed = int(sum(event.length for event in self._episodes))
        environment_rows = int(self._index) * int(self.schema.num_envs)
        self._manifest: dict[str, Any] = {
            "file": self.path.name,
            "bytes": int(self.path.stat().st_size),
            "rows": int(self._index),
            "environment_rows": environment_rows,
            "frames": int(self._frames),
            "episodes": len(self._episodes),
            "successes": int(sum(1 for event in self._episodes if event.success)),
            "claimed_rows": claimed,
            "orphan_rows": int(environment_rows - claimed),
            "fps": float(self.schema.fps),
            "envs": int(self.schema.num_envs),
            "env_index": int(self.env_index),
            "frame_envs": int(self.schema.frame_envs),
            "views": [camera.view for camera in self.schema.cameras],
            "lenses": {
                camera.view: dict(camera.lens) for camera in self.schema.cameras if camera.lens is not None
            },
            "camera_products": {
                camera.view: [
                    {
                        "name": kind,
                        "role": camera.product_role(kind),
                    }
                    for kind in camera.data_types
                ]
                for camera in self.schema.cameras
            },
            "camera_isp": {
                camera.view: dict(camera.isp)
                for camera in self.schema.cameras
                if camera.isp is not None
            },
            "frame_encoding": self.encoding,
            "channels": [channel.path for channel in self.schema.channels],
            "scene_bodies": [channel.name for channel in self.schema.channels if channel.role == ROLE_SCENE],
            "schema_version": int(self.schema.version),
            "rerun": str(getattr(self._rr, "__version__", "")),
        }
        return dict(self._manifest)

    # ------------------------------------------------------------------ inside

    def _check_open(self) -> None:
        """Refuses a write to a recording that has been closed.

        Raises:
            RecordingError: If :meth:`close` has run.
        """
        if self._closed:
            raise RecordingError(
                f"the recording at {self.path} is closed; its footer is written at the flush, so nothing can be added "
                f"to it afterwards"
            )
