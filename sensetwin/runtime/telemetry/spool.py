"""Strict sequential chunk storage for complete scientific telemetry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TextIO

from sensetwin.runtime.telemetry.records import Record

_FORMAT = "sensetwin.telemetry.chunks.v1"


class ArtifactIncompleteError(RuntimeError):
    """A scientific artifact cannot be trusted as complete."""


class ChunkSpool:
    """Streams records to sequential JSONL chunks with a verified manifest."""

    def __init__(self, root: str | Path, *, chunk_size: int = 128) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            raise ValueError("artifact spool directory must be empty")
        self.chunk_size = chunk_size
        self._handle: TextIO | None = None
        self._chunk_index = -1
        self._chunk_records = 0
        self._record_count = 0
        self._first_seq: int | None = None
        self._last_seq: int | None = None
        self._closed = False
        self._failure: ArtifactIncompleteError | None = None

    @property
    def record_count(self) -> int:
        """Number of records admitted before any failure."""
        return self._record_count

    def append(self, record: Record) -> None:
        """Writes one record, rolling chunks at the configured capacity."""
        if self._closed:
            raise ArtifactIncompleteError("cannot append to a closed spool")
        try:
            line = json.dumps(record.to_dict(), allow_nan=False) + "\n"
            self._check_seq(record)
            self._ensure_handle()
            self._handle.write(line)
            self._account(record)
        except Exception as exc:  # noqa: BLE001 - strict artifact boundary
            self._fail(exc)
            raise self._failure from exc

    def flush(self) -> None:
        """Commits buffered chunk bytes without finalizing the manifest."""
        if self._failure is not None:
            raise self._failure
        try:
            self._flush_handle()
        except OSError as exc:
            self._fail(exc)
            raise self._failure from exc

    def close(self) -> None:
        """Finalizes once and repeats a stored failure on later calls."""
        if self._closed:
            self._raise_closed_failure()
            return
        try:
            self._finish()
        except ArtifactIncompleteError as exc:
            self._closed = True
            self._failure = exc
            raise
        self._closed = True

    def _finish(self) -> None:
        self.flush()
        self._close_handle()
        self.finalize()

    def _raise_closed_failure(self) -> None:
        if self._failure is not None:
            raise self._failure

    def _flush_handle(self) -> None:
        if self._handle is not None:
            self._handle.flush()

    def finalize(self) -> None:
        """Writes and validates the manifest before publishing it."""
        if self._failure is not None:
            raise self._failure
        self.flush()
        self._close_handle()
        temporary = self.root / "manifest.jsonl.tmp"
        self._write_manifest_strict(temporary)
        self._validate_manifest(temporary)
        temporary.replace(self.root / "manifest.jsonl")

    def _write_manifest_strict(self, path: Path) -> None:
        try:
            self._write_manifest(path)
        except OSError as exc:
            message = "artifact manifest write failed"
            raise ArtifactIncompleteError(message) from exc

    def _validate_manifest(self, path: Path) -> None:
        try:
            self.validate(path)
        except ArtifactIncompleteError:
            path.unlink(missing_ok=True)
            raise

    def validate(self, manifest: str | Path | None = None) -> None:
        """Rejects missing, altered, or sequence-inconsistent chunks."""
        path = self._manifest_path(manifest)
        try:
            with path.open(encoding="utf-8") as stream:
                self._validate_stream(stream)
        except ArtifactIncompleteError:
            raise
        except (OSError, ValueError, KeyError, StopIteration) as exc:
            message = "artifact manifest is invalid"
            raise ArtifactIncompleteError(message) from exc

    def _manifest_path(self, manifest: str | Path | None) -> Path:
        if manifest is None:
            return self.root / "manifest.jsonl"
        return Path(manifest)

    def _validate_stream(self, stream: TextIO) -> None:
        header = json.loads(next(stream))
        self._validate_header(header)
        expected = 0
        previous = None
        first = None
        total = 0
        for line in stream:
            row = self._validate_row(expected, json.loads(line), previous)
            if first is None:
                first = row["first_seq"]
            previous = row["last_seq"]
            total += row["records"]
            expected += 1
        self._validate_totals(header, expected, total, first, previous)

    def _check_seq(self, record: Record) -> None:
        expected = 0 if self._last_seq is None else self._last_seq + 1
        if record.seq != expected:
            message = "artifact sequence is not contiguous"
            raise ArtifactIncompleteError(message)

    def _ensure_handle(self) -> None:
        if self._handle is not None and self._chunk_records < self.chunk_size:
            return
        self._close_handle()
        self._chunk_index += 1
        self._chunk_records = 0
        path = self._chunk_path(self._chunk_index)
        self._handle = path.open("x", encoding="utf-8", buffering=1)

    def _account(self, record: Record) -> None:
        self._chunk_records += 1
        self._record_count += 1
        if self._first_seq is None:
            self._first_seq = record.seq
        self._last_seq = record.seq

    def _close_handle(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def _fail(self, exc: BaseException) -> None:
        self._failure = ArtifactIncompleteError(
            f"scientific artifact write failed: {type(exc).__name__}",
        )
        try:
            self._close_handle()
        except OSError:
            pass

    def _chunk_path(self, index: int) -> Path:
        return self.root / f"chunk-{index:08d}.jsonl"

    def _write_manifest(self, path: Path) -> None:
        with path.open("x", encoding="utf-8") as stream:
            self._write_header(stream)
            for index in range(self._chunk_index + 1):
                row = self._inspect_chunk(index)
                stream.write(json.dumps(row, sort_keys=True) + "\n")

    def _write_header(self, stream: TextIO) -> None:
        header = {
            "format": _FORMAT,
            "complete": True,
            "chunk_count": self._chunk_index + 1,
            "record_count": self._record_count,
            "first_seq": self._first_seq,
            "last_seq": self._last_seq,
        }
        stream.write(json.dumps(header, sort_keys=True) + "\n")

    def _inspect_chunk(self, index: int) -> dict[str, Any]:
        path = self._chunk_path(index)
        digest = hashlib.sha256()
        count = 0
        first = None
        last = None
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                seq = json.loads(line)["seq"]
                first = seq if first is None else first
                last = seq
                count += 1
        return {
            "chunk": index,
            "path": path.name,
            "records": count,
            "first_seq": first,
            "last_seq": last,
            "bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        }

    def _validate_header(self, header: dict[str, Any]) -> None:
        valid = header.get("format") == _FORMAT and header.get("complete")
        if not valid:
            raise ArtifactIncompleteError("artifact is not marked complete")

    def _validate_row(
        self,
        expected: int,
        row: dict[str, Any],
        previous: int | None,
    ) -> dict[str, Any]:
        inspected = self._inspect_chunk(expected)
        if row != inspected:
            message = f"chunk {expected} failed validation"
            raise ArtifactIncompleteError(message)
        self._validate_sequence(inspected, previous)
        return inspected

    def _validate_sequence(
        self,
        row: dict[str, Any],
        previous: int | None,
    ) -> None:
        if row["first_seq"] is None:
            self._validate_empty(row)
            return
        self._validate_nonempty(row, previous)

    def _validate_empty(self, row: dict[str, Any]) -> None:
        if row["records"] != 0:
            raise ArtifactIncompleteError("empty chunk contains records")

    def _validate_nonempty(
        self,
        row: dict[str, Any],
        previous: int | None,
    ) -> None:
        expected = 0 if previous is None else previous + 1
        contiguous = row["records"] == row["last_seq"] - row["first_seq"] + 1
        if row["first_seq"] != expected or not contiguous:
            raise ArtifactIncompleteError("chunk sequence is not contiguous")

    def _validate_totals(
        self,
        header: dict[str, Any],
        chunks: int,
        records: int,
        first: int | None,
        last: int | None,
    ) -> None:
        expected = (chunks, records, first, last)
        actual = (header["chunk_count"], header["record_count"],
                  header["first_seq"], header["last_seq"])
        if actual != expected:
            message = "artifact totals do not match chunks"
            raise ArtifactIncompleteError(message)
        if records != self._record_count:
            raise ArtifactIncompleteError("artifact record count changed")
