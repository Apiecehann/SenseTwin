"""Tests for ordered diagnostic writing and strict scientific artifacts."""
from __future__ import annotations

import json
from threading import Event, get_ident

import pytest

from sensetwin.runtime.telemetry import (
    ArtifactIncompleteError,
    ChunkSpool,
    Record,
    RuntimeTelemetry,
)
from sensetwin.runtime.telemetry.writer import SingleWriter


class OrderedSink:
    """Captures batches and can block the first write deterministically."""

    def __init__(self, *, block=False, fail_once=False) -> None:
        self.batches = []
        self.thread_ids = set()
        self.block = block
        self.fail_once = fail_once
        self.started = Event()
        self.release = Event()
        self.close_calls = 0

    def write(self, records) -> None:
        self.thread_ids.add(get_ident())
        self.started.set()
        if self.block:
            assert self.release.wait(5)
        if self.fail_once:
            self.fail_once = False
            raise OSError("transient sink failure")
        self.batches.append(tuple(records))

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self.close_calls += 1


def _records(count: int) -> list[Record]:
    return [Record("scalar", "x", seq=index, value=float(index))
            for index in range(count)]


def test_single_writer_preserves_submission_order() -> None:
    sink = OrderedSink()
    writer = SingleWriter(sink, capacity=8)
    try:
        assert writer.submit(_records(20)) is True
        assert writer.flush() is True
    finally:
        writer.close()
        writer.close()

    flattened = [item for batch in sink.batches for item in batch]
    assert [item.seq for item in flattened] == list(range(20))
    assert len(sink.thread_ids) == 1
    assert sink.close_calls == 1


def test_writer_queue_overflow_is_counted_without_blocking() -> None:
    sink = OrderedSink(block=True)
    writer = SingleWriter(sink, capacity=1)
    try:
        assert writer.submit(_records(1)) is True
        assert sink.started.wait(5)
        assert writer.submit(_records(1)) is True
        assert writer.submit(_records(1)) is False
        assert writer.dropped_count == 1
    finally:
        sink.release.set()
        writer.close()

    assert writer.flush() is False
    flattened = [item for batch in sink.batches for item in batch]
    assert [item.seq for item in flattened] == [0, 0]


def test_writer_continues_after_a_transient_sink_failure() -> None:
    sink = OrderedSink(fail_once=True)
    writer = SingleWriter(sink, capacity=4)
    try:
        writer.submit(_records(1))
        assert writer.flush() is False
        writer.submit(_records(1))
        assert writer.flush() is True
        assert writer.failure_count == 1
        assert [batch[0].seq for batch in sink.batches] == [0]
    finally:
        writer.close()


def test_diagnostic_close_in_finally_survives_control_exception() -> None:
    sink = OrderedSink()
    telemetry = RuntimeTelemetry(sink)
    with pytest.raises(ValueError, match="control failed"):
        try:
            telemetry.lifecycle("episode.start")
            raise ValueError("control failed")
        finally:
            telemetry.close()
            telemetry.close()

    assert sink.close_calls == 1
    assert telemetry.flush() is False
    assert telemetry.snapshot()["closed"] is True


def test_chunk_spool_rolls_sequential_files_and_keeps_all_content(
    tmp_path,
) -> None:
    spool = ChunkSpool(tmp_path / "artifact", chunk_size=2)
    for record in _records(5):
        spool.append(record)
    spool.flush()
    spool.close()
    spool.close()

    chunks = sorted(spool.root.glob("chunk-*.jsonl"))
    rows = []
    for chunk in chunks:
        lines = chunk.read_text().splitlines()
        rows.extend(json.loads(line) for line in lines)
    manifest = spool.root / "manifest.jsonl"
    header = json.loads(manifest.read_text().splitlines()[0])

    assert [row["seq"] for row in rows] == list(range(5))
    assert [row["value"] for row in rows] == list(range(5))
    assert len(chunks) == 3
    assert header["complete"] is True
    assert header["record_count"] == 5
    spool.validate()


def test_missing_chunk_makes_artifact_close_fail_repeatedly(tmp_path) -> None:
    spool = ChunkSpool(tmp_path / "artifact", chunk_size=1)
    for record in _records(2):
        spool.append(record)
    spool.flush()
    (spool.root / "chunk-00000000.jsonl").unlink()

    with pytest.raises(ArtifactIncompleteError):
        spool.close()
    with pytest.raises(ArtifactIncompleteError):
        spool.close()


def test_altered_chunk_is_rejected_by_manifest_validation(tmp_path) -> None:
    spool = ChunkSpool(tmp_path / "artifact", chunk_size=2)
    for record in _records(2):
        spool.append(record)
    spool.close()
    chunk = spool.root / "chunk-00000000.jsonl"
    chunk.write_text(chunk.read_text().replace('"value": 0.0',
                                               '"value": 9.0'))

    with pytest.raises(ArtifactIncompleteError):
        spool.validate()


def test_artifact_finalization_runs_in_finally(tmp_path) -> None:
    spool = ChunkSpool(tmp_path / "artifact")
    with pytest.raises(ValueError, match="control failed"):
        try:
            spool.append(_records(1)[0])
            raise ValueError("control failed")
        finally:
            spool.close()

    assert (spool.root / "manifest.jsonl").is_file()
    spool.validate()
    spool.close()


def test_out_of_order_artifact_record_is_a_strict_failure(tmp_path) -> None:
    spool = ChunkSpool(tmp_path / "artifact")
    spool.append(_records(1)[0])
    with pytest.raises(ArtifactIncompleteError):
        spool.append(Record("scalar", "x", seq=4, value=4.0))
    with pytest.raises(ArtifactIncompleteError):
        spool.close()


def test_sink_close_failure_does_not_escape() -> None:
    class CloseFailureSink(OrderedSink):
        def close(self) -> None:
            raise OSError("close failed")

    writer = SingleWriter(CloseFailureSink(), capacity=2)
    writer.close()
    writer.close()

    assert writer.failure_count == 1
