"""Bounded audio-field seeking and independent event/frame stream cursors."""
from __future__ import annotations

from collections import deque
import json

import numpy as np

from .artifact_types import restore_object
from .replay_observation import _TYPES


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
    """Filter seekable JSONL with bounded per-kind cursors and overlap."""

    def __init__(self, source, arrays) -> None:
        self.source = source
        self.arrays = arrays
        self.buffers = {kind: deque() for kind in ("droplet", "event",
                                                   "frame", "microphone")}
        self.previous = {kind: None for kind in self.buffers}
        self.pending = {kind: None for kind in self.buffers}
        self._positions = dict.fromkeys(self.buffers, 0)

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
        pending = self.pending["microphone"]
        if pending is not None:
            rows += (pending["value"],)
        return tuple(_restore(row, self.arrays) for row in rows)

    def _next(self, kind: str, first: int, last: int) -> tuple:
        self._drop_before(kind, first)
        self.source.seek(self._positions[kind])
        buffered = self.buffers[kind]
        while True:
            row = self.pending[kind] or self._read_row(kind)
            if row is None:
                break
            self.pending[kind] = None
            if self._retain(kind, row, last, buffered):
                break
        return tuple(row for row in buffered if _sample(row) < last)

    def _retain(self, kind, row, last, buffered):
        if row["kind"] != kind:
            return False
        if _sample(row["value"]) < last:
            buffered.append(row["value"])
            return False
        self.pending[kind] = row
        return True

    def _drop_before(self, kind, first) -> None:
        buffered = self.buffers[kind]
        while buffered and _sample(buffered[0]) < first:
            self.previous[kind] = buffered.popleft()

    def _read_row(self, kind):
        line = self.source.readline()
        if not line:
            return None
        self._positions[kind] = self.source.tell()
        return json.loads(line)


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
