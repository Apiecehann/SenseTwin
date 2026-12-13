"""Tests for bounded telemetry state, lifecycle, and diagnostics."""
from __future__ import annotations

import json
import tracemalloc

import pytest

from sensetwin.runtime.telemetry import BoundedRing, Record, RuntimeTelemetry


class MemorySink:
    """Records ordered batches and lifecycle calls for assertions."""

    def __init__(self, *, fail_write=False, fail_flush=False) -> None:
        self.batches = []
        self.fail_write = fail_write
        self.fail_flush = fail_flush
        self.flush_calls = 0
        self.close_calls = 0

    def write(self, records) -> None:
        if self.fail_write:
            raise OSError("sink unavailable")
        self.batches.append(tuple(records))

    def flush(self) -> None:
        self.flush_calls += 1
        if self.fail_flush:
            raise OSError("flush unavailable")

    def close(self) -> None:
        self.close_calls += 1


def test_ring_overflow_preserves_sequence_and_drop_count() -> None:
    ring = BoundedRing(2)
    for index in range(3):
        ring.append(Record("scalar", "x", value=float(index)))

    state = ring.snapshot()

    assert [item.seq for item in state.records] == [1, 2]
    assert state.first_seq == 1
    assert state.last_seq == 2
    assert state.next_seq == 3
    assert state.dropped_count == 1
    assert len(ring) == 2


def test_ring_clear_keeps_cumulative_accounting() -> None:
    ring = BoundedRing(1)
    ring.append(Record("event", "first"))
    ring.append(Record("event", "second"))
    ring.clear()

    state = ring.snapshot()

    assert state.records == ()
    assert state.first_seq is None
    assert state.last_seq is None
    assert state.next_seq == 2
    assert state.dropped_count == 1


def test_default_retains_lifecycle_and_bounded_summaries() -> None:
    sink = MemorySink()
    telemetry = RuntimeTelemetry(sink, capacity=8, summary_every=3)
    try:
        telemetry.event("noisy", step=1)
        telemetry.scalar("force", 2.0)
        telemetry.lifecycle("episode.start", episode=4)
        telemetry.scalar("force", 4.0)

        state = telemetry.summary(force=True)
        names = [item.name for item in state["records"]]

        assert names == ["telemetry.summary", "episode.start",
                         "telemetry.summary"]
        assert state["event_count"] == 2
        assert state["scalar_count"] == 2
        assert state["aggregates"]["force"]["total"] == 6.0
        assert state["aggregates"]["force"]["minimum"] == 2.0
        assert state["aggregates"]["force"]["maximum"] == 4.0
    finally:
        telemetry.close()


def test_exact_trace_is_explicit_and_ring_reports_overflow() -> None:
    sink = MemorySink()
    telemetry = RuntimeTelemetry(
        sink, capacity=2, queue_capacity=16, trace=True,
    )
    try:
        telemetry.event("a")
        telemetry.scalar("x", 1.0)
        telemetry.event("b")
        state = telemetry.snapshot()

        assert [item.seq for item in state["records"]] == [1, 2]
        assert state["ring_dropped_count"] == 1
        assert state["first_seq"] == 1
        assert state["last_seq"] == 2
    finally:
        telemetry.close()


def test_flush_export_and_close_are_idempotent(tmp_path) -> None:
    sink = MemorySink()
    telemetry = RuntimeTelemetry(sink)
    target = tmp_path / "diagnostics.json"
    telemetry.lifecycle("started")
    try:
        assert telemetry.flush() is True
        assert telemetry.flush() is True
        assert telemetry.export(target) is True
        first = target.read_bytes()
        assert telemetry.export(target) is True
        assert target.read_bytes() == first
        assert json.loads(first)["records"][0]["name"] == "started"
    finally:
        telemetry.close()
        telemetry.close()

    assert sink.close_calls == 1
    assert len(sink.batches) == 1
    telemetry.lifecycle("too.late")
    assert telemetry.snapshot()["records_after_close"] == 1


def test_sink_failures_are_counted_without_escaping() -> None:
    sink = MemorySink(fail_write=True, fail_flush=True)
    telemetry = RuntimeTelemetry(sink)
    try:
        telemetry.lifecycle("started")
        assert telemetry.flush() is False
        state = telemetry.snapshot()
        assert state["sink_failure_count"] == 2
    finally:
        telemetry.close()

    assert sink.close_calls == 1


def test_failed_diagnostic_export_returns_false(tmp_path) -> None:
    telemetry = RuntimeTelemetry(MemorySink())
    try:
        telemetry.lifecycle("started")
        target = tmp_path / "missing" / "diagnostics.json"
        assert telemetry.export(target) is False
        assert telemetry.snapshot()["export_failure_count"] == 1
    finally:
        telemetry.close()


def test_million_default_events_keep_memory_bounded() -> None:
    telemetry = RuntimeTelemetry(
        MemorySink(), capacity=32, summary_every=100_000,
    )
    try:
        tracemalloc.start()
        for _ in range(1_000_000):
            telemetry.event("control.step")
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        state = telemetry.snapshot()
        assert peak < 2_000_000
        assert state["event_count"] == 1_000_000
        assert len(state["records"]) == 10
        assert state["aggregates"] == {}
    finally:
        telemetry.close()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object()])
def test_invalid_scalars_do_not_poison_aggregates(value) -> None:
    telemetry = RuntimeTelemetry(MemorySink())
    try:
        telemetry.scalar("force", value)
        state = telemetry.snapshot()
        assert state["invalid_scalar_count"] == 1
        assert state["aggregates"] == {}
    finally:
        telemetry.close()


def test_aggregate_cardinality_is_bounded() -> None:
    telemetry = RuntimeTelemetry(MemorySink(), max_series=1)
    try:
        telemetry.scalar("first", 1.0)
        telemetry.scalar("second", 2.0)
        state = telemetry.snapshot()
        assert state["aggregation_overflow_count"] == 1
        assert set(state["aggregates"]) == {"first"}
    finally:
        telemetry.close()
