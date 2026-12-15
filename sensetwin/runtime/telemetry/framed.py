"""Bounded framed-binary telemetry chunks with sequential recovery."""
from __future__ import annotations

import hashlib
import gc
import json
from pathlib import Path
import struct

from sensetwin.runtime.telemetry.records import Record

_HEADER = struct.Struct("<I")
_MAGIC = b"STFRAME1\n"


def _positive_chunk(value):
    if value <= 0:
        raise ValueError("chunk_size must be positive")


class BinaryChunkSpool:
    """Write length-prefixed records; retain only counters, never records."""

    def __init__(self, root, *, chunk_size=128, resume=False):
        _positive_chunk(chunk_size)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self._closed = False
        self._handle = None
        self._chunk_index = -1
        self._chunk_records = 0
        self.record_count = 0
        if resume:
            self._recover()
        elif any(self.root.iterdir()):
            raise ValueError("artifact spool directory must be empty")

    def _recover(self):
        manifest = self.root / "manifest.jsonl"
        if manifest.exists():
            self._recover_manifest(manifest)
            return
        self._recover_chunks()

    def _recover_manifest(self, manifest):
        with manifest.open(encoding="utf-8") as stream:
            header = json.loads(next(stream))
            count = 0
            last = None
            for line in stream:
                last = json.loads(line)
                count += 1
        self._chunk_index = count - 1
        self.record_count = int(header["record_count"])
        self._chunk_records = last["records"] if last else 0

    def _recover_chunks(self):
        chunks = sorted(self.root.glob("chunk-*.frames"))
        if not chunks:
            return
        self._chunk_index = int(chunks[-1].stem.split("-")[1])
        with chunks[-1].open("rb") as stream:
            while _read_frame(stream) is not None:
                self.record_count += 1
                self._chunk_records += 1

    def append(self, record: Record) -> None:
        if self._closed:
            raise RuntimeError("cannot append to a closed spool")
        self._check_seq(record)
        payload = json.dumps(record.to_dict(), allow_nan=False,
                             sort_keys=True).encode("utf-8")
        self._ensure_handle()
        self._handle.write(_HEADER.pack(len(payload)) + payload)
        self._chunk_records += 1
        self.record_count += 1

    def _check_seq(self, record):
        expected = self.record_count or 0
        if record.seq != expected:
            raise ValueError("artifact sequence is not contiguous")

    def _ensure_handle(self):
        if self._handle is not None and (
                self._chunk_records < self.chunk_size):
            return
        if self._handle is not None:
            gc.collect()
        self._close_handle()
        self._chunk_index += 1
        self._chunk_records = 0
        path = self.root / f"chunk-{self._chunk_index:08d}.frames"
        self._handle = path.open("xb")

    def flush(self):
        if self._handle is not None:
            self._handle.flush()

    def close(self):
        if self._closed:
            return
        self.flush()
        self._close_handle()
        self._write_manifest()
        self._closed = True

    def _close_handle(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def _write_manifest(self):
        header = {"format": "sensetwin.telemetry.frames.v1",
                  "complete": True, "chunk_count": self._chunk_index + 1,
                  "record_count": self.record_count}
        temporary = self.root / "manifest.jsonl.tmp"
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(header) + "\n")
            for index in range(self._chunk_index + 1):
                row = self._inspect(index)
                stream.write(json.dumps(row) + "\n")
        temporary.replace(self.root / "manifest.jsonl")

    def _inspect(self, index):
        return _inspect_chunk(self.root, index)


def _inspect_chunk(root, index):
    root = Path(root)
    digest = hashlib.sha256()
    count = 0
    first = None
    last = None
    path = root / f"chunk-{index:08d}.frames"
    with path.open("rb") as stream:
        for payload in _frames(stream):
            digest.update(payload[0])
            record = json.loads(payload[1])
            first = record["seq"] if first is None else first
            last = record["seq"]
            count += 1
    return {"chunk": index, "path": path.name, "records": count,
            "first_seq": first, "last_seq": last,
            "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def _read_frame(stream):
    size = _frame_size(stream.read(_HEADER.size))
    if size is None:
        return None
    payload = _frame_payload(stream, size)
    return _HEADER.pack(size), payload


def _frame_size(header):
    if not header:
        return None
    size = _HEADER.unpack(_complete_header(header))[0]
    if size > 64 * 1024 * 1024:
        raise ValueError("frame exceeds fixed capacity")
    return size


def _complete_header(header):
    if len(header) != _HEADER.size:
        raise ValueError("truncated frame header")
    return header


def _frame_payload(stream, size):
    payload = stream.read(size)
    if len(payload) != size:
        raise ValueError("truncated frame payload")
    return payload


def _frames(stream):
    while True:
        payload = _read_frame(stream)
        if payload is None:
            return
        yield payload


def iter_spool_records(root):
    """Yield records sequentially, validating the finalized manifest first."""
    root = Path(root)
    for row in _validated_chunks(root):
        yield from _chunk_records(root, row)


def _validated_chunks(root):
    with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if header.get("format") != "sensetwin.telemetry.frames.v1":
            raise ValueError("unsupported telemetry spool format")
        expected = 0
        for line in stream:
            row = json.loads(line)
            _validate_chunk(root, expected, row)
            expected += 1
            yield row


def _validate_chunk(root, expected, row):
    actual = _inspect_chunk(root, expected)
    if row != actual:
        raise ValueError("telemetry chunk failed validation")


def _chunk_records(root, row):
    with (root / row["path"]).open("rb") as chunk:
        for frame in _frames(chunk):
            yield _record_from_dict(json.loads(frame[1]))


def _record_from_dict(value):
    fields = tuple((key, item) for key, item in value.items()
                   if key not in ("kind", "name", "seq", "step", "value"))
    return Record(value["kind"], value["name"], seq=value["seq"],
                  step=value.get("step"), value=value.get("value"),
                  fields=fields)
