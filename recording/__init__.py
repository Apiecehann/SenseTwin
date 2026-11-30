"""Module 11 — Recording.

A run writes one ``.rrd`` and that file is the run's archive: the training dataset is derived from it, the viewer
replays it, and an analysis reads it afterwards. This package is the whole of that interface.

* :mod:`recording.schema` — the vocabulary: every entity path, what its columns mean, and the schema document a
  recording carries so a reader describes the file from the file. Pure: no SDK, no simulator.
* :mod:`recording.recorder` — :class:`~recording.recorder.RunRecorder`, the one writer. One row per control step per
  channel, one JPEG per recorded camera view, one line per episode at the step it ended on.
* :mod:`recording.reader` — :func:`~recording.reader.read_recording`, which turns a file back into numpy arrays, an
  episode log and the schema's own vocabulary.
* :mod:`recording.sdk` — the one place the rerun SDK is imported, so nothing else has to have it.

``docs/11-recording`` is the design; ``export.readers.recording`` is what turns a recording into a training dataset.
"""

from __future__ import annotations

from recording.reader import Recording, read_recording, recording_path
from recording.recorder import APPLICATION_ID, ROW_SOURCES, RunRecorder
from recording.schema import (
    CAMERA_KINDS,
    ENCODING_JPEG,
    ENCODING_RAW,
    FRAME_ENCODINGS,
    RECORDING_SUFFIX,
    ROLE_DIAGNOSTIC,
    ROLE_OBSERVATION,
    ROLE_STATE,
    ROLE_ACTION,
    SCOPE_ENVIRONMENT,
    SCOPE_RECORDED,
    SCHEMA_VERSION,
    TIMELINE_STEP,
    TIMELINE_TIME,
    CameraSpec,
    ChannelSpec,
    EpisodeEvent,
    RecordingError,
    RunSchema,
    build_schema,
    camera_path,
    observation_path,
)

__all__ = [
    "APPLICATION_ID",
    "CAMERA_KINDS",
    "ENCODING_JPEG",
    "ENCODING_RAW",
    "FRAME_ENCODINGS",
    "RECORDING_SUFFIX",
    "ROLE_ACTION",
    "ROLE_DIAGNOSTIC",
    "ROLE_OBSERVATION",
    "ROLE_STATE",
    "ROW_SOURCES",
    "SCOPE_ENVIRONMENT",
    "SCOPE_RECORDED",
    "SCHEMA_VERSION",
    "TIMELINE_STEP",
    "TIMELINE_TIME",
    "CameraSpec",
    "ChannelSpec",
    "EpisodeEvent",
    "Recording",
    "RecordingError",
    "RunRecorder",
    "RunSchema",
    "build_schema",
    "camera_path",
    "observation_path",
    "read_recording",
    "recording_path",
]
