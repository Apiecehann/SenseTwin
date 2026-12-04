"""Reading a run back out of its recording.

The recording is the archive — a dataset is derived from it (`export.readers.recording`), an analysis reads it
afterwards — so this module is the *only* thing that knows how the rerun SDK's reader API is shaped, and everything
above it speaks :class:`Recording`: plain numpy arrays, one episode log, and the schema's own vocabulary.

Four facts about reading a ``.rrd`` were measured on the installed SDK (0.37.2) and shape everything here:

* **An entity can arrive as several chunks.** Rerun splits a chunk when a timeline's values stop being sorted, so one
  path's rows can be spread over several record batches. Every entity is therefore merged and sorted by step rather
  than assumed to be one batch in order — and two rows at one step is refused, because a step is a row.
* **An index column cannot be turned into a Python datetime without ``pandas``.** ``to_pydict`` raises on the
  nanosecond ``log_time`` column in this environment, so columns are read one at a time by name and only the two the
  schema uses — ``step`` and ``sim_time`` — are touched.
* **An image buffer comes back as raw bytes, whatever it holds.** A JPEG frame is a blob, a raw frame is
  ``height * width * 3`` bytes and a depth plane is ``height * width * 4``: the format component declares the size, the
  archetype declares the dtype, and the buffer is reinterpreted rather than parsed. Which of the two colour forms a file
  holds is declared in its schema, and a file that disagrees with its own declaration is refused rather than guessed at.
* **Rerun's reader is an *experimental* API.** ``rerun.experimental.RrdReader`` is the only way into a file from
  Python in this version: there is no ``rerun.data``, and the schema, the chunks and the reader are all reached
  through here. That is why the whole SDK surface this module uses is four functions, and they are
  :mod:`recording.reader_sdk`'s rather than this face's.

A recording without a footer — one whose writer was killed instead of closed — cannot be enumerated through the
manifest path, so this falls back to streaming the file whole. That is a fallback and not a normal path: the recorder
always closes (`recording.recorder`).

The parts, in one-way order: :mod:`recording.reader_sdk` is the rerun API and the rows it decodes,
:mod:`recording.reader_align` merges and aligns those rows, and :mod:`recording.reader_handle` is the
:class:`Recording` they are read back into. Everything that moved is re-exported below, so
``from recording.reader import ...`` is still the way in, and the two entry points stay here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from sensetwin.learning.recording.schema import ENCODING_JPEG, ENCODING_RAW, EPISODE_EVENT, EPISODE_ROW, RECORDING_SUFFIX, ROLE_DIAGNOSTIC, RUN_IDENTITY, RUN_SCHEMA, RUN_SPEC, TIMELINE_STEP, CameraSpec, EpisodeEvent, RecordingError, RunSchema

__all__ = ["PAYLOAD_COLUMNS", "Recording", "read_recording", "recording_path"]

from sensetwin.learning.recording.reader_align import (
    KIND_OF_ENCODING,
    _aligned,
    _aligned_depth,
    _aligned_frames,
    _aligned_hdr,
    _check_encoding,
    _events,
    _identity,
    _merge as _merge,
    _merge_many,
    _required,
    _timeline,
)
from sensetwin.learning.recording.reader_handle import Recording
from sensetwin.learning.recording.reader_sdk import PAYLOAD_COLUMNS, _Rows, _STEP_COLUMN, _bytes_of, _chunks, _decode, _kind_of, _shape_of, _steps


def recording_path(candidate: str | Path) -> Path:
    """Returns the recording a path names, whether it names the file or the directory holding it.

    A run directory holds one recording and it is called :data:`~recording.schema.RECORDING_SUFFIX` away from the run's
    own name, so "the recording of this run" is a path a caller can hand over without knowing which of the two it is.

    Args:
        candidate: A ``.rrd`` file, or a directory containing one.

    Returns:
        The file.

    Raises:
        RecordingError: If a directory holds no recording, naming what it does hold.
    """
    target = Path(candidate)
    if target.is_dir():
        inside = target / f"recording{RECORDING_SUFFIX}"
        if not inside.exists():
            raise RecordingError(
                f"{target} holds no recording{RECORDING_SUFFIX}; a run directory holds the one file a run writes, and "
                f"this one holds {sorted(entry.name for entry in target.iterdir())}"
            )
        return inside
    return target


def read_recording(path: str | Path) -> Recording:
    """Reads one recording back.

    Args:
        path: The ``.rrd`` to read.

    Returns:
        The recording, with every channel the schema names aligned to the step timeline.

    Raises:
        RecordingError: If the file is missing, holds no schema document, holds a channel whose rows do not line up
            with the step timeline, or holds two rows at one step — each naming the entity and the disagreement.
    """
    path = Path(path)
    if not path.exists():
        raise RecordingError(f"no recording at {path}")
    parts: dict[str, list[_Rows]] = {}
    texts: dict[str, str] = {}
    for chunk in _chunks(path):
        # Rerun reports an entity path with a leading slash and the schema writes one without: `run/schema` in the
        # schema is `/run/schema` in the file. Everything below is keyed the way the schema spells it, so the slash is
        # dropped here rather than compared twice.
        entity = str(chunk.entity_path).lstrip("/")
        if entity == "__properties" or not entity:
            continue
        batch = chunk.to_record_batch()
        kind = _kind_of(batch)
        if kind is None:
            continue
        decoded = _decode(entity, batch, kind)
        if isinstance(decoded, str):
            texts[entity] = decoded
        else:
            parts.setdefault(entity, []).append(decoded)

    rows: dict[str, _Rows] = {}
    for entity in list(parts):
        rows[entity] = _merge_many(parts.pop(entity))

    if RUN_SCHEMA not in texts:
        raise RecordingError(
            f"{path} holds no schema document at {RUN_SCHEMA!r}, so nothing describes what its columns are; it holds "
            f"{sorted(list(rows) + list(texts))}"
        )
    schema = RunSchema.from_dict(json.loads(texts[RUN_SCHEMA]))
    identity = _identity(texts)

    steps = _timeline(rows, path)
    envs = int(schema.num_envs)
    channels = {}
    for channel in schema.channels:
        # A diagnostic of the recorded environment only is one value per row, not one per environment: the middle axis
        # exists for every channel so that a reader has one shape to remember, and it is 1 where the channel says so.
        row_envs = envs if channel.per_environment else 1
        channels[channel.path] = _aligned(rows, channel.path, steps, channel.width, row_envs, path)
    row_index = _aligned(rows, EPISODE_ROW, steps, 1, envs, path) if EPISODE_ROW in rows else None

    images: dict[str, tuple[tuple[bytes, ...], ...]] = {}
    depth: dict[str, np.ndarray] = {}
    hdr: dict[str, tuple[np.ndarray, ...]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    for camera in schema.cameras:
        per_env: list[tuple[bytes, ...]] = []
        hdr_per_env: list[np.ndarray] = []
        for env in range(schema.frame_envs):
            single = None if schema.frame_envs == 1 else env
            rgb_path = camera.rgb_path_for(single)
            if rgb_path is not None and rgb_path in rows:
                _check_encoding(rows[rgb_path], camera, path)
                per_env.append(_aligned_frames(rows, rgb_path, steps, path))
                recorded = rows[rgb_path].size
                if recorded is not None:
                    sizes[camera.view] = recorded
            depth_path = camera.depth_path_for(single)
            if depth_path is not None and depth_path in rows:
                depth[camera.view] = _aligned_depth(rows, depth_path, steps, path)
            hdr_path = camera.hdr_path_for(single)
            if hdr_path is not None and hdr_path in rows:
                hdr_per_env.append(_aligned_hdr(rows, hdr_path, steps, path))
                recorded = rows[hdr_path].size
                if recorded is not None:
                    sizes.setdefault(camera.view, recorded)
        if per_env:
            images[camera.view] = tuple(per_env)
        if hdr_per_env:
            hdr[camera.view] = tuple(hdr_per_env)
    return Recording(
        path=path,
        schema=schema,
        identity=identity,
        steps=steps,
        channels=channels,
        events=_events(rows, path),
        images=images,
        depth=depth,
        hdr=hdr,
        entities=tuple(sorted(list(rows) + list(texts))),
        sizes=sizes,
        row_index=row_index,
    )
