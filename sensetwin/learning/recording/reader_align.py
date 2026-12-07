"""Merging an entity's chunks, and aligning a channel to the step timeline.

One entity can arrive as several chunks, out of order, and a channel is only usable once it is one row per control
step: this is where chunks are merged, a view's frames are checked against the encoding the file declares, and the
values become the ``(rows, environments, width)`` arrays a reader hands out. It reads :class:`_Rows` from
:mod:`recording.reader_sdk` and nothing else there.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sensetwin.learning.recording.reader_sdk import _Rows, _STEP_COLUMN
from sensetwin.learning.recording.schema import ENCODING_JPEG, ENCODING_RAW, EPISODE_EVENT, RUN_IDENTITY, RUN_SPEC, CameraSpec, EpisodeEvent, RecordingError

KIND_OF_ENCODING: dict[str, str] = {ENCODING_JPEG: "image", ENCODING_RAW: "frame"}
"""Frame encoding to the archetype a file must hold for it, which is what a reader checks a file's own declaration of."""


# ---------------------------------------------------------------------- merging and aligning


def _merge(first: _Rows, second: _Rows) -> _Rows:
    """Merges two chunks of one entity into one set of rows, sorted by step.

    Args:
        first: Rows already read.
        second: More rows of the same entity.

    Returns:
        The two merged.

    Raises:
        RecordingError: If the two chunks hold rows of different widths, or a step appears twice.
    """
    return _merge_many((first, second))


def _merge_many(chunks: Sequence[_Rows]) -> _Rows:
    """Assemble one entity once, preserving row/payload order (docs/learning/recording/README.md)."""
    first = chunks[0]
    for part in chunks[1:]:
        if first.values.shape[1:] != part.values.shape[1:]:
            raise RecordingError(
                f"{first.path} arrived as {first.values.shape[1:]} and "
                f"{part.values.shape[1:]}; one channel is one width for a whole run"
            )
    steps = np.concatenate([part.steps for part in chunks])
    order = None
    if steps.size > 1 and np.any(np.diff(steps) <= 0):
        order = np.argsort(steps, kind="stable")
        steps = steps[order]
        duplicates = np.flatnonzero(np.diff(steps) == 0)
        if duplicates.size:
            repeated = int(steps[duplicates[0]])
            raise RecordingError(
                f"{first.path} holds more than one row at step {repeated}; a step is a row, "
                "so a recording that has two cannot be ordered"
            )
    values = np.concatenate([part.values for part in chunks])
    payloads = tuple(payload for part in chunks for payload in part.payloads)
    if order is not None:
        values = values[order]
        if len(payloads) == steps.size:
            payloads = tuple(payloads[index] for index in order)
    return _Rows(
        path=first.path,
        steps=steps,
        values=values,
        payloads=payloads,
        size=next((part.size for part in chunks if part.size is not None), None),
        dtype=next(
            (part.dtype for part in chunks if part.dtype is not None),
            None,
        ),
        kind=first.kind,
    )


def _check_encoding(entry: _Rows, camera: CameraSpec, file: Path) -> None:
    """Checks a view's colour frames were stored the way the file's own schema says they were.

    A recording declares its frame encoding, and the archetype an entity arrived as says what it actually is: reading a
    raw frame as a JPEG would decode nonsense and reading a JPEG as raw would reshape one, so the disagreement is
    refused here rather than discovered by whoever uses the frame.

    Args:
        entry: The view's rows.
        camera: The view's spec, which declares the encoding.
        file: The file, for a message.

    Raises:
        RecordingError: If the archetype and the declaration disagree.
    """
    expected = KIND_OF_ENCODING[camera.encoding]
    if entry.kind != expected:
        raise RecordingError(
            f"{file} declares camera view {camera.view!r} stored as {camera.encoding!r} and its frames arrived as "
            f"{entry.kind!r}, which is what {KIND_OF_ENCODING.get(entry.kind, entry.kind)!r} frames look like; a "
            f"recording that disagrees with its own schema cannot be read"
        )


def _identity(texts: Mapping[str, str]) -> dict[str, Any]:
    """Returns what a run said about itself, from every static document it logged.

    The identity and the task's own description are two documents and one answer: a caller asking a recording what it
    was wants both, and the fields do not collide — the identity is written before an environment exists and the spec
    only after, so where they did collide the later one would be the truth anyway.

    Args:
        texts: Entity path to the text each static document held.

    Returns:
        The merged identity.
    """
    merged: dict[str, Any] = {}
    for entity in (RUN_IDENTITY, RUN_SPEC):
        if entity not in texts:
            continue
        try:
            payload = json.loads(texts[entity])
        except json.JSONDecodeError as exc:
            raise RecordingError(f"the static document at {entity!r} is not JSON: {exc}") from exc
        merged.update(payload if isinstance(payload, dict) else {"value": payload})
    return merged


def _timeline(rows: Mapping[str, _Rows], path: Path) -> np.ndarray:
    """Returns the step timeline of a recording: every step any per-step channel recorded, ascending.

    Args:
        rows: Every entity read.
        path: The file, for a message.

    Returns:
        ``(N,)`` int64 step indices.

    Raises:
        RecordingError: If the recording holds no rows on the step timeline, skips a step, or holds two rows at one
            step — the last two both being ways for a row to be missing or doubled, which is what the timeline is for.
    """
    for entity, entry in rows.items():
        if entry.steps.size and np.any(np.diff(entry.steps) == 0):
            repeated = int(entry.steps[np.flatnonzero(np.diff(entry.steps) == 0)[0]])
            raise RecordingError(
                f"{entity} holds more than one row at step {repeated}; a step is a row, so a recording that has two "
                f"cannot be ordered"
            )
    found = [entry.steps for entry in rows.values() if entry.steps.size]
    if not found:
        raise RecordingError(f"{path} holds no rows on the {_STEP_COLUMN!r} timeline, so it recorded no control step")
    steps = np.unique(np.concatenate(found)).astype(np.int64)
    gaps = np.flatnonzero(np.diff(steps) > 1) if steps.size > 1 else np.empty(0, dtype=np.int64)
    if gaps.size:
        at = int(gaps[0])
        raise RecordingError(
            f"{path} jumps from step {int(steps[at])} to {int(steps[at + 1])}; a run records every control step, so a "
            f"gap means part of the recording is missing"
        )
    return steps


def _aligned(
    rows: Mapping[str, _Rows], path: str, steps: np.ndarray, width: int, envs: int, file: Path
) -> np.ndarray:
    """Returns one channel's values, checked against the recording's step timeline and split per environment.

    A row holds every environment's value for a channel, flattened environment-major, so a channel reads back as
    ``(rows, environments, width)`` and one environment's episode is a slice of the first two axes.

    Args:
        rows: Every entity read.
        path: The channel's entity path.
        steps: The recording's step timeline.
        width: Columns the schema declares per environment.
        envs: Environments each row carries.
        file: The file, for a message.

    Returns:
        ``(N, environments, width)`` values.

    Raises:
        RecordingError: If the channel is missing, is not recorded at every step, or is at another width.
    """
    entry = _required(rows, path, file, steps)
    expected = int(envs) * int(width)
    if entry.values.shape[1] != expected:
        raise RecordingError(
            f"{path} holds {entry.values.shape[1]} value(s) per row where its schema declares {width} column(s) for "
            f"each of {envs} environment(s), which is {expected}"
        )
    return entry.values.reshape(steps.size, int(envs), int(width))


def _aligned_frames(rows: Mapping[str, _Rows], path: str, steps: np.ndarray, file: Path) -> tuple[bytes, ...]:
    """Returns one camera view's frames, checked against the recording's step timeline.

    Args:
        rows: Every entity read.
        path: The view's entity path.
        steps: The recording's step timeline.
        file: The file, for a message.

    Returns:
        One encoded frame per row.

    Raises:
        RecordingError: If the view is missing or short of a step.
    """
    return _required(rows, path, file, steps).payloads


def _aligned_depth(rows: Mapping[str, _Rows], path: str, steps: np.ndarray, file: Path) -> np.ndarray:
    """Returns one camera view's depth planes, checked against the recording's step timeline.

    Args:
        rows: Every entity read.
        path: The view's entity path.
        steps: The recording's step timeline.
        file: The file, for a message.

    Returns:
        ``(N, height, width)`` float32 metres.

    Raises:
        RecordingError: If the view is missing, short of a step, or carries no size to reshape by.
    """
    entry = _required(rows, path, file, steps)
    if entry.size is None:
        raise RecordingError(f"{path} holds depth rows with no format component, so no size to read them at")
    height, width = entry.size
    return entry.values.reshape(steps.size, height, width).astype(np.float32)


def _aligned_hdr(
    rows: Mapping[str, _Rows],
    path: str,
    steps: np.ndarray,
    file: Path,
) -> np.ndarray:
    """Returns one camera view's HDR images as float32 radiance."""
    entry = _required(rows, path, file, steps)
    if entry.size is None:
        raise RecordingError(
            f"{path} holds HDR rows with no format component"
        )
    if entry.dtype != np.dtype(np.float32):
        raise RecordingError(
            f"{path} holds {entry.dtype} HDR pixels; HDR radiance is "
            "float32"
        )
    height, width = entry.size
    images = [
        np.frombuffer(payload, dtype=np.float32).reshape(height, width, 3)
        for payload in entry.payloads
    ]
    return np.stack(images).astype(np.float32, copy=False)


def _required(rows: Mapping[str, _Rows], path: str, file: Path, steps: np.ndarray) -> _Rows:
    """Returns one entity's rows, refusing one that is absent or does not line up with the step timeline.

    Args:
        rows: Every entity read.
        path: The entity's path.
        file: The file, for a message.
        steps: The recording's step timeline.

    Returns:
        The entity's rows.

    Raises:
        RecordingError: If it is missing, has the wrong row count, or is recorded at other steps.
    """
    entry = rows.get(path)
    if entry is None:
        raise RecordingError(f"{file} declares a channel at {path!r} and holds no rows for it")
    if entry.steps.size != steps.size or not np.array_equal(entry.steps, steps):
        missing = int(np.setdiff1d(steps, entry.steps).size)
        raise RecordingError(
            f"{path} holds {entry.steps.size} row(s) where the recording has {steps.size} step(s); {missing} step(s) "
            f"of it are missing, and a channel short of a step cannot be aligned with the states beside it"
        )
    return entry


def _events(rows: Mapping[str, _Rows], file: Path) -> tuple[EpisodeEvent, ...]:
    """Returns every episode that closed in a recording, in the order they closed.

    Args:
        rows: Every entity read.
        file: The file, for a message.

    Returns:
        The episodes, each carrying the step it ended on.

    Raises:
        RecordingError: If an episode's line is not a JSON object with the fields the schema names.
    """
    entry = rows.get(EPISODE_EVENT)
    if entry is None:
        return ()
    events: list[EpisodeEvent] = []
    for index, payload in enumerate(entry.payloads):
        step = int(entry.steps[index])
        for line in payload.decode("utf-8").splitlines():
            if not line:
                continue
            try:
                recorded = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RecordingError(f"{file} holds an episode line that is not JSON: {exc}") from exc
            missing = [key for key in ("env_id", "index", "length", "success") if key not in recorded]
            if missing:
                raise RecordingError(f"{file} holds the episode line {line!r}, which has no {missing}")
            events.append(
                EpisodeEvent(
                    env_id=int(recorded["env_id"]),
                    index=int(recorded["index"]),
                    length=int(recorded["length"]),
                    success=bool(recorded["success"]),
                    extra={
                        key: value
                        for key, value in recorded.items()
                        if key not in ("env_id", "index", "length", "success")
                    },
                    step=step,
                )
            )
    return tuple(events)
