"""Incremental atomic writer for replay-audio observation artifacts."""
from __future__ import annotations

from io import BytesIO
from dataclasses import fields, is_dataclass, replace
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np

from .replay_observation import (
    FORMAT, SAMPLE_RATE, STREAM_BLOCK_SAMPLES, VERSION, _json_default,
    _stream_records, _stream_time, _validate_duration,
)

_STREAM_ORDER = {"droplet": 0, "event": 1, "frame": 2,
                 "microphone": 3}


class ObservationArtifactWriter:
    """Atomically persist fixed scene, ordered records and bounded blocks."""

    def __init__(self, path, observation, *, world=0) -> None:
        _validate_duration(observation)
        self.path = Path(path)
        self._temporary = NamedTemporaryFile(
            dir=self.path.parent, prefix=self.path.name + ".",
            suffix=".tmp", delete=False)
        self._archive = None
        self._stream = None
        self._audio_plan = None
        self._audio_member = None
        self._audio_name = None
        self._audio_dtype = None
        try:
            self._archive = ZipFile(
                self._temporary, "w", ZIP_DEFLATED)
            self._start_scene(observation, world)
        except BaseException:
            self._abort()
            raise

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            self._abort()
            return False
        self._close_records()
        self._archive.close()
        self._temporary.close()
        Path(self._temporary.name).replace(self.path)

    def _start_scene(self, observation, world) -> None:
        text, record, arrays = _scene_manifest(observation, world)
        refs = _stream_references(record)
        self._references = refs
        self._shapes = {name: tuple(value["__shape__"])
                        for name, value in record.get("fields", record).items()
                        if name.endswith("_48k")}
        self._audio_plan = _audio_plan(observation)
        self._archive.writestr("manifest.json", text)
        self._fixed_arrays = _fixed_arrays(arrays)
        self._stream = self._archive.open(
            "streams.jsonl", "w", force_zip64=True)

    def write_streams(self, records) -> None:
        """Consume canonical (kind, value) records once in stream order."""
        previous_kind, previous_sample = -1, -1
        for kind, value in records:
            order = _STREAM_ORDER[kind]
            sample = round(_stream_time(value) * SAMPLE_RATE)
            if order < previous_kind or (order == previous_kind
                                         and sample < previous_sample):
                raise ValueError("audio observation streams are not ordered")
            encoded = _stream_value(value)
            row = json.dumps({"kind": kind, "value": encoded},
                             default=_stream_default)
            self._stream.write(row.encode("utf-8") + b"\n")
            previous_kind, previous_sample = order, sample

    def write_audio_blocks(self, blocks) -> None:
        """Consume (field, chunk index, flat C-order samples) in order."""
        self._close_records()
        pending = self._audio_plan
        for name, index, values in blocks:
            expected = next(pending, None)
            if not _expected_block(name, index, expected):
                raise ValueError(
                    f"audio block {(name, index)!r} does not follow "
                    f"{(expected)!r}")
            self._write_audio_block(name, index, values)
        _require_complete(pending)
        self._close_audio_field()

    def _close_records(self) -> None:
        if self._stream is None:
            return
        self._stream.close()
        self._archive.writestr("arrays.npz", self._fixed_arrays)
        self._stream = None

    def _abort(self) -> None:
        self._close_resources()
        self._temporary.close()
        Path(self._temporary.name).unlink(missing_ok=True)

    def _close_resources(self) -> None:
        for resource in (self._audio_member, self._stream, self._archive):
            if resource is not None:
                resource.close()

    def _write_audio_block(self, name, index, values) -> None:
        _validate_block(name, index, values, self._shapes)
        if self._audio_name != name:
            self._close_audio_field()
            self._start_audio_field(name, values)
        if values.dtype != self._audio_dtype:
            raise ValueError(f"audio dtype changed for {name}")
        self._audio_member.write(values.tobytes(order="C"))

    def _start_audio_field(self, name, values) -> None:
        if values.dtype.hasobject:
            raise ValueError(f"audio dtype for {name} requires pickle")
        self._audio_name = name
        self._audio_dtype = values.dtype
        reference = self._references[self._audio_name]
        member = ZipInfo(f"streams/{reference}.npy")
        member.compress_type = ZIP_STORED
        self._audio_member = self._archive.open(
            member, "w", force_zip64=True)
        header = {
            "descr": np.lib.format.dtype_to_descr(self._audio_dtype),
            "fortran_order": False,
            "shape": self._shapes[self._audio_name]}
        np.lib.format.write_array_header_1_0(self._audio_member, header)

    def _close_audio_field(self) -> None:
        if self._audio_member is None:
            return
        self._audio_member.close()
        self._audio_member = None
        self._audio_name = None
        self._audio_dtype = None


def _fixed_arrays(arrays):
    with BytesIO() as out:
        np.savez_compressed(out, **arrays)
        return out.getvalue()


def _scene_manifest(observation, world):
    arrays = {}
    seed = observation.microphone_seed
    if seed is None:
        seed = observation.seed
    fixed = replace(
        observation, microphone_seed=seed, events=(), droplet_events=(),
        group_object_frames=(), microphone_frames=())
    record = _json_default(fixed, arrays)
    encoded = record.get("fields", record)
    for name in ("events", "droplet_events", "group_object_frames",
                 "microphone_frames"):
        encoded.pop(name, None)
    payload = {"format": FORMAT, "version": VERSION, "world": int(world),
               "observation": record}
    text = json.dumps(payload, default=lambda value: _json_default(
        value, arrays))
    record = json.loads(text)["observation"]
    stream_arrays = set(_stream_references(record).values())
    fixed_arrays = {name: values for name, values in arrays.items()
                    if name not in stream_arrays}
    return text, record, fixed_arrays


def _stream_value(value):
    if is_dataclass(value):
        return _json_default(value, {})
    return value


def _stream_default(value):
    if isinstance(value, np.ndarray):
        raise ValueError(
            "stream records cannot contain arrays; "
            "use fixed scene or telemetry")
    return _json_default(value, {})


def _expected_block(name, index, expected):
    if (name, index) != expected:
        raise ValueError(
            f"audio block {(name, index)!r} does not follow {expected!r}")
    return True


def _require_complete(pending):
    if next(pending, None) is not None:
        raise ValueError("audio blocks are incomplete")


def save_observation_artifact(observation, path, *, world=0,
                               stream_records, audio_blocks):
    """Write v5 from explicit single-pass stream and audio-block inputs."""
    with ObservationArtifactWriter(path, observation, world=world) as writer:
        writer.write_streams(stream_records)
        writer.write_audio_blocks(audio_blocks)


def _stream_references(record) -> dict[str, str]:
    fields = record.get("fields", record)
    refs = {name for name, value in fields.items()
            if name.endswith("_48k") and isinstance(value, dict)
            and "__array__" in value}
    return {name: fields[name]["__array__"] for name in refs}


def _audio_plan(observation):
    for field in _array_fields(observation):
        values = getattr(observation, field.name)
        for block in range(_block_count(values)):
            yield field.name, block


def _audio_blocks(observation):
    for field in _array_fields(observation):
        yield from _field_audio_blocks(field.name, getattr(
            observation, field.name))


def _field_audio_blocks(name, values):
    if not values.flags.c_contiguous:
        raise ValueError("audio fields must be C-contiguous")
    flat = values.reshape(-1)
    size = _chunk_size(values.shape)
    for block, first in enumerate(range(0, flat.size, size)):
        yield name, block, flat[first:first + size]


def _array_fields(observation):
    return (field for field in fields(observation)
            if field.name.endswith("_48k"))


def _block_count(values):
    size = _chunk_size(values.shape)
    count = values.size + size - 1
    return count // size


def _chunk_size(shape):
    rows = int(np.prod(shape[:-1], dtype=np.int64))
    return STREAM_BLOCK_SAMPLES * rows


def _validate_block(name, index, values, shapes) -> None:
    values = np.asarray(values)
    shape = shapes[name]
    size = _chunk_size(shape)
    width = min(size, _values_size(shape) - index * size)
    if values.ndim != 1 or values.shape != (width,):
        raise ValueError(f"invalid audio block for {name}")
    if not values.dtype.hasobject:
        return
    raise ValueError(f"audio dtype for {name} requires pickle")


def _values_size(shape):
    return int(np.prod(shape, dtype=np.int64))
