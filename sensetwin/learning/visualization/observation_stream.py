"""Bounded audio-field seeking and forward-only event/frame streams."""
from __future__ import annotations

from collections import deque
import json

import numpy as np

from .artifact_types import restore_object
from .replay_observation import _TYPES

_KIND_ORDER = {"droplet": 0, "event": 1, "frame": 2, "microphone": 3}


class StoredAudioField:
    """Seek one ZIP_STORED NPY field without retaining episode history."""

    def __init__(self, archive, member, value, n_samples) -> None:
        self.info = archive.getinfo(member)
        if self.info.compress_type != 0:
            raise ValueError(f"audio field {member} must be ZIP_STORED")
        with archive.open(self.info) as source:
            shape, fortran, dtype = _read_header(source)
            self.data_offset = self.info.header_offset + source.tell()
            self.header_size = source.tell()
        self._validate(value, shape, fortran, dtype, n_samples)
        self.shape = shape
        self.dtype = dtype
        self.row_width = int(np.prod(shape[:-1], dtype=np.int64))

    def _validate(self, value, shape, fortran, dtype, n_samples) -> None:
        _validate_layout(shape, fortran, value)
        _validate_dtype(shape, dtype, n_samples)
        expected = self.data_offset - self.info.header_offset
        expected += int(np.prod(shape)) * dtype.itemsize
        if expected != self.info.file_size:
            raise ValueError("audio NPY byte count does not match shape")

    def read(self, archive, first: int, last: int):
        count = last - first
        values = np.empty(self.shape[:-1] + (count,), dtype=self.dtype)
        rows = values.reshape(self.row_width, count)
        row_bytes = count * self.dtype.itemsize
        with archive.open(self.info) as source:
            for row in range(self.row_width):
                offset = self.header_size + (
                    row * self.shape[-1] + first) * self.dtype.itemsize
                source.seek(offset)
                raw = source.read(row_bytes)
                if len(raw) != row_bytes:
                    raise ValueError("audio NPY window is truncated")
                rows[row] = np.frombuffer(raw, dtype=self.dtype)
        return values


def _read_header(source):
    version = np.lib.format.read_magic(source)
    if version not in ((1, 0), (2, 0)):
        raise ValueError(f"unsupported audio NPY version: {version}")
    read_header = (np.lib.format.read_array_header_1_0
                   if version == (1, 0)
                   else np.lib.format.read_array_header_2_0)
    return read_header(source)


def _validate_layout(shape, fortran, value) -> None:
    if fortran or tuple(shape) != tuple(value["__shape__"]):
        raise ValueError("audio NPY shape does not match manifest")


def _validate_dtype(shape, dtype, n_samples) -> None:
    if dtype.hasobject or not shape or shape[-1] != n_samples:
        raise ValueError("invalid audio NPY dtype or sample count")


class OrderedStreamReader:
    """Read ordered JSONL records once, retaining only the active overlap."""

    def __init__(self, source, arrays) -> None:
        self.source = source
        self.arrays = arrays
        self.buffers = {kind: deque() for kind in ("droplet", "event",
                                                   "frame", "microphone")}
        self.previous = {kind: None for kind in self.buffers}
        self.kind = ""
        self.pending = None

    def events(self, first: int, last: int) -> tuple:
        self._next("droplet", first, last)
        return tuple(_restore(row, self.arrays)
                     for row in self._next("event", first, last))

    def droplets(self, first: int, last: int) -> tuple:
        return tuple(_restore(row, self.arrays)
                     for row in self._next("droplet", first, last))

    def frames(self, first: int, last: int) -> tuple:
        return tuple(_restore(row, self.arrays)
                     for row in self._next("frame", first, last))

    def microphone_frames(self, first: int, last: int) -> tuple:
        rows = self._next("microphone", first, last)
        previous = self.previous["microphone"]
        if previous is not None:
            rows = (previous,) + rows
        pending = self.pending
        if pending is not None and pending["kind"] == "microphone":
            rows += (pending["value"],)
        return tuple(_restore(row, self.arrays) for row in rows)

    def _next(self, kind: str, first: int, last: int) -> tuple:
        self._drop_before(kind, first)
        buffered = self.buffers[kind]
        while self.kind <= kind:
            if self._accept(kind, last):
                break
        return tuple(row for row in buffered if _sample(row) < last)

    def _drop_before(self, kind, first) -> None:
        buffered = self.buffers[kind]
        while buffered and _sample(buffered[0]) < first:
            self.previous[kind] = buffered.popleft()

    def _accept(self, kind, last) -> bool:
        row = self._read_row()
        if row is None:
            self.kind = "z"
            return True
        self.kind = row["kind"]
        if self.kind != kind:
            return self._defer_kind(kind, row)
        return self._buffer_or_pend(kind, row, last)

    def _defer_kind(self, kind, row):
        if _KIND_ORDER[self.kind] < _KIND_ORDER[kind]:
            self.buffers[self.kind].append(row["value"])
            self.pending = None
            return False
        self.pending = row
        return True

    def _read_row(self):
        if self.pending is not None:
            row, self.pending = self.pending, None
            return row
        line = self.source.readline()
        if not line:
            return None
        return json.loads(line)

    def _buffer_or_pend(self, kind, row, last) -> bool:
        if _sample(row["value"]) < last:
            self.buffers[kind].append(row["value"])
            return False
        self.pending = row
        return True


def _restore(row, arrays):
    if isinstance(row, dict) and "__type__" in row:
        return restore_object(row, _TYPES[row["__type__"]], arrays, _TYPES)
    return row


def _sample(row) -> int:
    if isinstance(row, list):
        time_s = row[0]
    else:
        value = row.get("fields", row)
        time_s = value["time_s"] if "time_s" in value else value[0]
    return round(float(time_s) * 48000)
