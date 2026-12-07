"""The SDK seam: the rerun reader call, and the rows one record batch becomes.

Rerun's reader is *experimental*: ``rerun.experimental.RrdReader`` is the only way into a file from Python in this
version, so the whole SDK surface this package's reader uses is the handful of functions here rather than spread
among the aligners that consume what they decode. :class:`_Rows` lives here with them, because the seam builds one
and the aligners read one, and neither module may import the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from sensetwin.learning.recording.schema import TIMELINE_STEP, RecordingError

_STEP_COLUMN = TIMELINE_STEP
"""The column this module orders and aligns by. Named once, because everything below addresses it."""

PAYLOAD_COLUMNS: dict[str, str] = {
    "text": "TextDocument:text",
    "image": "EncodedImage:blob",
    "frame": "Image:buffer",
    "depth": "DepthImage:buffer",
    "log": "TextLog:text",
    "scalars": "Scalars:scalars",
}
"""Archetype name to the column it carries, which is how a chunk is decoded: by what it holds, not by where it is.

``image`` is a JPEG-encoded colour frame and ``frame`` is a raw one; the two exist because a recording stores colour
frames one of two ways, and both are read here so that the choice is a writer's setting and not a reader's restriction.
"""


@dataclass(frozen=True, slots=True)
class _Rows:
    """One entity's rows as they arrived — possibly several chunks' worth, possibly out of order.

    Attributes:
        path: The entity path.
        steps: ``(rows,)`` int64 step indices, ascending and unique once merged.
        values: ``(rows, width)`` numbers for a scalar or depth channel, ``(rows, 0)`` for a channel that is bytes.
        payloads: One byte payload per row for a channel that is bytes: an encoded or raw frame, or a log row.
        size: ``(height, width)`` for a channel that declares one, ``None`` otherwise.
        dtype: The pixel dtype a raw image format declares, or ``None``
            for non-image rows.
        kind: Which archetype it arrived as, one of :data:`PAYLOAD_COLUMNS`' keys.
    """

    path: str
    steps: np.ndarray
    values: np.ndarray
    payloads: tuple[bytes, ...] = ()
    size: tuple[int, int] | None = None
    dtype: np.dtype[Any] | None = None
    kind: str = "scalars"


# ---------------------------------------------------------------------- the SDK seam


def _chunks(path: Path) -> Iterator[Any]:
    """Yields every chunk of a recording, through rerun's reader API.

    Args:
        path: The ``.rrd`` to read.

    Yields:
        One chunk per entity per run of sorted timeline values.

    Raises:
        RecordingError: If rerun is not importable, or the file cannot be opened.
    """
    try:
        import rerun.experimental as rrx  # noqa: PLC0415 - the reader API, optional and experimental
    except ImportError as exc:
        raise RecordingError(
            f"reading a recording needs the rerun SDK's reader, which is not importable: {exc}"
        ) from exc
    reader = rrx.RrdReader(str(path))
    try:
        # The manifest path, which is what a properly closed recording has.
        stream = reader.store().stream()
    except Exception:  # noqa: BLE001 - a recording with no footer has no manifest; rerun says to stream it whole
        try:
            stream = reader.stream()
        except Exception as exc:  # noqa: BLE001 - report the file, not the SDK's exception type
            raise RecordingError(f"could not read the recording at {path}: {exc}") from exc
    for chunk in stream:
        yield chunk


def _kind_of(batch: Any) -> str | None:
    """Returns which archetype a record batch holds, or ``None`` for a batch this module does not read.

    Args:
        batch: The record batch.

    Returns:
        One of :data:`PAYLOAD_COLUMNS`' keys, or ``None``.
    """
    names = set(batch.schema.names)
    for kind, column in PAYLOAD_COLUMNS.items():
        if column in names:
            return kind
    return None


def _decode(entity: str, batch: Any, kind: str) -> _Rows | str:
    """Decodes one chunk into rows, or into the text a static document holds.

    Args:
        entity: The entity path the chunk sits at.
        batch: The record batch.
        kind: What the batch holds, from :func:`_kind_of`.

    Returns:
        The rows, or the text of a static document.

    Raises:
        RecordingError: If a scalar channel's rows are not all the same width, or a depth buffer is not the size its
            own format component declares.
    """
    if kind == "text":
        return str(batch.column(PAYLOAD_COLUMNS["text"])[0].as_py()[0])
    if kind in ("image", "frame", "depth"):
        payloads = tuple(
            _buffer_bytes(batch.column(PAYLOAD_COLUMNS[kind])[index]) for index in range(batch.num_rows)
        )
        size = None
        dtype = None
        values = np.empty((batch.num_rows, 0), dtype=np.float64)
        if kind in ("frame", "depth"):
            archetype = "Image" if kind == "frame" else "DepthImage"
            format_column = batch.column(f"{archetype}:format")
            described = _format_of(format_column[0].as_py())
            size = _shape_of(described)
            dtype = _pixel_dtype(described, kind)
            channels = 3 if kind == "frame" else 1
            expected = size[0] * size[1] * channels * dtype.itemsize
            for payload in payloads:
                if len(payload) != expected:
                    raise RecordingError(
                        f"{entity} holds a {kind} frame of {len(payload)} byte(s) where its format says "
                        f"{size[0]}x{size[1]} ({expected} bytes)"
                    )
            if kind == "depth":
                values = np.stack([np.frombuffer(payload, dtype=np.float32) for payload in payloads])
        return _Rows(
            path=entity,
            steps=_steps(batch),
            values=values,
            payloads=payloads,
            size=size,
            dtype=dtype,
            kind=kind,
        )
    if kind == "log":
        lines = [
            tuple(str(entry) for entry in batch.column(PAYLOAD_COLUMNS["log"])[index].as_py())
            for index in range(batch.num_rows)
        ]
        return _Rows(
            path=entity,
            steps=_steps(batch),
            values=np.empty((len(lines), 0), dtype=np.float64),
            payloads=tuple("\n".join(row).encode("utf-8") for row in lines),
            kind=kind,
        )
    rows = [batch.column(PAYLOAD_COLUMNS["scalars"])[index].as_py() for index in range(batch.num_rows)]
    widths = {len(row) for row in rows}
    if len(widths) > 1:
        raise RecordingError(
            f"{entity} holds rows of different widths ({sorted(widths)}); one channel is one width for a whole run"
        )
    width = widths.pop() if widths else 0
    values = np.empty((len(rows), width), dtype=np.float64)
    for index, row in enumerate(rows):
        values[index] = np.asarray(row, dtype=np.float64)
    return _Rows(path=entity, steps=_steps(batch), values=values)


def _buffer_bytes(value: Any) -> bytes:
    """Copy Arrow byte buffers without constructing a Python integer per byte."""
    import pyarrow as pa

    current = value
    while isinstance(current, (pa.ListScalar, pa.LargeListScalar, pa.FixedSizeListScalar)):
        values = current.values
        if pa.types.is_uint8(values.type):
            return values.to_numpy(zero_copy_only=False).tobytes()
        if len(values) != 1:
            break
        current = values[0]
    return _bytes_of(value.as_py())


def _bytes_of(payload: Any) -> bytes:
    """Returns the bytes of an image buffer, whichever shape the SDK handed them over in.

    Args:
        payload: A buffer component value: bytes, or a list holding them.

    Returns:
        The bytes.
    """
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return bytes(payload)
    if isinstance(payload, list) and len(payload) == 1:
        return _bytes_of(payload[0])
    return bytes(bytearray(np.asarray(payload, dtype=np.uint8).reshape(-1).tolist()))


def _shape_of(payload: Any) -> tuple[int, int]:
    """Returns the ``(height, width)`` an image format component declares.

    Args:
        payload: The format component value, a list holding one description.

    Returns:
        Height and width in pixels.

    Raises:
        RecordingError: If the component carries no size at all.
    """
    described = _format_of(payload)
    if not isinstance(described, dict) or "width" not in described:
        raise RecordingError(f"an image format component is {described!r}, which declares no width or height")
    return int(described["height"]), int(described["width"])


def _format_of(payload: Any) -> Any:
    """Returns the dictionary inside a one-element format component."""
    return payload[0] if isinstance(payload, list) else payload


def _pixel_dtype(described: Any, kind: str) -> np.dtype[Any]:
    """Decode the channel datatype rerun declares for a raw image."""
    import rerun as rr

    datatype = (
        described.get("channel_datatype")
        if isinstance(described, dict)
        else None
    )
    if datatype == rr.ChannelDatatype.U8.value:
        return np.dtype(np.uint8)
    if datatype == rr.ChannelDatatype.F32.value and kind == "frame":
        return np.dtype(np.float32)
    if datatype == rr.ChannelDatatype.F32.value and kind == "depth":
        return np.dtype(np.float32)
    raise RecordingError(
        f"a {kind} buffer declares channel datatype {datatype!r}, "
        "which is not uint8 RGB or float32 depth/HDR"
    )


def _steps(batch: Any) -> np.ndarray:
    """Returns one chunk's step indices.

    Args:
        batch: The record batch.

    Returns:
        ``(rows,)`` int64 step indices, or an empty array for a batch with no step column.
    """
    if _STEP_COLUMN not in batch.schema.names:
        return np.empty(0, dtype=np.int64)
    return np.asarray(batch.column(_STEP_COLUMN).to_numpy()).astype(np.int64)
