"""Bounded audio-field seeking and independent event/frame stream cursors."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import json

import numpy as np

from .artifact_types import restore_object
from .replay_observation import _TYPES, _compact_member, _freeze, _json_default
from ...sensors.audio.pbr_engine.physics.group.frames import GroupObjectFrame
from ...sensors.audio.pbr_engine.physics.group.model import GroupObject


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


def _shared_lines(source):
    source.seek(0)
    while line := source.readline():
        position = source.tell()
        yield line
        source.seek(position)


class OrderedStreamReader:
    """Read from independent JSONL handles or one shared seekable source."""

    def __init__(self, source, arrays) -> None:
        self.arrays = arrays
        self.buffers = {kind: deque() for kind in ("droplet", "event",
                                                   "frame", "microphone")}
        self.previous = dict.fromkeys(self.buffers)
        self.pending = dict.fromkeys(self.buffers)
        self._lines = {kind: iter(source()) if callable(source)
                       else _shared_lines(source) for kind in self.buffers}
        self._frame_bases = None

    def events(self, first: int, last: int) -> tuple:
        self._next("droplet", first, last)
        return tuple(_restore(row, self.arrays)
                     for row in self._next("event", first, last))

    def droplets(self, first: int, last: int) -> tuple:
        return tuple(_restore(row, self.arrays)
                     for row in self._next("droplet", first, last))

    def frames(self, first: int, last: int) -> tuple:
        cache = {}
        return tuple(self._restore_frame_row(row, cache)
                     for row in self._next("frame", first, last))

    def _restore_frame_row(self, row, cache):
        if not (isinstance(row, dict)
                and row.get("__type__") == "GroupObjectFrame"):
            return _restore(row, self.arrays)
        if self._frame_bases is None:
            frame = _restore(row, self.arrays)
            self._frame_bases = _FrameBases(frame.objects)
            return frame
        return _restore_frame(row, self._frame_bases, self.arrays, cache)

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
        buffered = self.buffers[kind]
        rows = map(json.loads, self._lines[kind])
        while (row := self.pending[kind] or next(rows, None)) is not None:
            self.pending[kind] = None
            if self._retain(kind, row, first, last):
                break
        return tuple(row for row in buffered if _sample(row) < last)

    def _retain(self, kind, row, first, last):
        if row["kind"] != kind:
            return False
        if _sample(row["value"]) < last:
            self.buffers[kind].append(row["value"])
            self._drop_before(kind, first)
            return False
        self.pending[kind] = row
        return True

    def _drop_before(self, kind, first) -> None:
        buffered = self.buffers[kind]
        while buffered and _sample(buffered[0]) < first:
            self.previous[kind] = buffered.popleft()


def _restore(row, arrays):
    if isinstance(row, dict) and "__type__" in row:
        cls = _TYPES.get(row["__type__"])
        if cls is None:
            raise ValueError(f"unsupported audio record {row['__type__']!r}")
        return restore_object(row, cls, arrays, _TYPES)
    return row


class _FrameBases:
    """Validate immutable streamed members against one restored base frame."""

    def __init__(self, objects) -> None:
        self.objects = objects
        self.indices = {member.id: index
                        for index, member in enumerate(objects)}
        self.templates = tuple(_encoded_member(member) for member in objects)
        self.signatures = tuple(_member_signature(member, member)
                                for member in self.templates)

    def restore_member(self, item, arrays, cache):
        fields, index = _member_fields(item, self.indices)
        if _member_signature(fields, self.templates[index]) == (
                self.signatures[index]):
            return self._restore_pose(index, fields, arrays, cache)
        restored = _restore_member_spec(fields, arrays)
        if _freeze(replace(restored, pose=self.objects[index].pose)) != (
                _freeze(self.objects[index])):
            return restored
        return self._restore_pose(index, fields, arrays, cache)

    def _restore_pose(self, index, fields, arrays, cache):
        pose = fields.get("pose", {"__type__": "ObjectPose", "fields": {}})
        return _compact_member(
            {"__member__": index, "pose": pose}, self.objects, cache, arrays)


def _member_fields(item, indices):
    _check_member_type(item)
    fields = item.get("fields", item)
    if not isinstance(fields, dict):
        raise ValueError("streamed group object member must be an object")
    index = indices.get(fields.get("id"))
    if index is None:
        raise ValueError("unknown streamed group object member")
    return fields, index


def _check_member_type(item):
    if not isinstance(item, dict):
        raise ValueError("streamed group object member must be an object")
    if item.get("__type__", "GroupObject") != "GroupObject":
        raise ValueError("invalid streamed group object member type")


def _encoded_member(member):
    if isinstance(member, dict):
        fields = member.get("fields", member)
    else:
        arrays = {}
        encoded = json.dumps(_json_default(member, {})["fields"],
                             default=lambda obj: _json_default(obj, arrays))
        fields = json.loads(encoded)
    return {key: value for key, value in fields.items() if key != "pose"}


def _member_signature(member, expected=None):
    immutable = _canonical(_encoded_member(member), expected)
    return json.dumps(immutable, sort_keys=True, separators=(",", ":"))


def _canonical(value, expected=None):
    if isinstance(value, dict):
        return _canonical_object(value, expected)
    if isinstance(value, list):
        return _canonical_list(value, expected)
    return value


def _canonical_object(value, expected):
    _check_marker(value, expected)
    if value.get("__type__") is not None and "fields" in value:
        return _canonical_object(value["fields"], _expected_fields(expected))
    template = _expected_fields(expected)
    return {key: _canonical(item, template.get(key))
            for key, item in value.items() if key != "__type__"}


def _expected_fields(expected):
    template = expected if isinstance(expected, dict) else {}
    if "__type__" not in template:
        return template
    return template.get("fields", template)


def _canonical_list(value, expected):
    template = expected if isinstance(expected, list) else ()
    return [_canonical(item, template[i] if i < len(template) else None)
            for i, item in enumerate(value)]


def _check_marker(value, expected):
    marker = value.get("__type__")
    if marker is not None and (not isinstance(expected, dict)
                               or marker != expected.get("__type__")):
        raise ValueError("streamed group object member type changed")


def _restore_member_spec(fields, arrays):
    record = {"__type__": "GroupObject", "fields": fields}
    try:
        return restore_object(record, GroupObject, arrays, _TYPES)
    except (KeyError, TypeError) as error:
        raise ValueError("invalid streamed group object member") from error


def _frame_items(row):
    fields = row.get("fields", row)
    if not isinstance(fields, dict) or set(fields) != {"time_s", "objects"}:
        raise ValueError("invalid streamed group object frame")
    items = fields["objects"]
    if not isinstance(items, (list, tuple)):
        raise ValueError("streamed group object frame needs objects")
    return fields, items


def _restore_frame(row, bases, arrays, cache):
    fields, items = _frame_items(row)
    objects = tuple(bases.restore_member(item, arrays, cache)
                    for item in items)
    if len(objects) != len(bases.objects):
        raise ValueError("streamed group object frame is missing members")
    return GroupObjectFrame(fields["time_s"], objects)


def _sample(row) -> int:
    if isinstance(row, list):
        time_s = row[0]
    else:
        value = row.get("fields", row)
        time_s = value["time_s"] if "time_s" in value else value[0]
    return round(float(time_s) * 48000)
