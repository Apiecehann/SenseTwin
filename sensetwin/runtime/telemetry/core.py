"""Runtime-owned telemetry core with isolated diagnostic failures."""
from __future__ import annotations

import json
from os import PathLike
from pathlib import Path
from threading import RLock
from typing import Any, Mapping

from sensetwin.runtime.telemetry.aggregator import ScalarAggregator
from sensetwin.runtime.telemetry.protocols import DiagnosticSink
from sensetwin.runtime.telemetry.records import (
    Record,
    event_record,
    scalar_record,
)
from sensetwin.runtime.telemetry.ring import BoundedRing
from sensetwin.runtime.telemetry.writer import SingleWriter


class RuntimeTelemetry:
    """Aggregates observations and retains only opted-in live detail."""

    def __init__(
        self,
        sink: DiagnosticSink,
        *,
        capacity: int = 1024,
        queue_capacity: int = 1024,
        summary_every: int = 10_000,
        max_series: int = 256,
        trace: bool = False,
    ) -> None:
        if summary_every <= 0:
            raise ValueError("summary_every must be positive")
        self._ring = BoundedRing(capacity)
        self._aggregates = ScalarAggregator(max_series)
        self._writer = SingleWriter(sink, capacity=queue_capacity)
        self._summary_every = summary_every
        self._trace = trace
        self._lock = RLock()
        self._closed = False
        self._observations = 0
        self._event_count = 0
        self._scalar_count = 0
        self._records_after_close = 0
        self._export_failures = 0

    def event(
        self,
        name: str,
        *,
        step: int | None = None,
        **fields: Any,
    ) -> int | None:
        """Counts an event and retains it only in explicit trace mode."""
        with self._lock:
            if not self._accept():
                return None
            self._event_count += 1
            self._observe()
            if not self._trace:
                return None
            return self._emit(event_record(name, fields, step=step))

    def scalar(
        self,
        name: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        """Aggregates a scalar and retains it only in explicit trace mode."""
        with self._lock:
            if not self._accept():
                return
            self._scalar_count += 1
            numeric = self._coerce_scalar(value)
            self._retain_scalar(name, numeric, step)
            self._observe()

    def _coerce_scalar(self, value: float) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError, OverflowError):
            self._aggregates.invalid_count += 1
            return None

    def _retain_scalar(
        self,
        name: str,
        value: float | None,
        step: int | None,
    ) -> None:
        if value is None:
            return
        accepted = self._aggregates.update(name, value)
        if accepted and self._trace:
            self._emit(scalar_record(name, value, step=step))

    def lifecycle(self, name: str, **fields: Any) -> int:
        """Retains one lifecycle event independently of trace opt-in."""
        with self._lock:
            if not self._accept():
                return -1
            self._event_count += 1
            self._observe()
            return self._emit(event_record(name, fields))

    def summary(self, *, force: bool = False) -> Mapping[str, Any]:
        """Returns counters and emits a summary when its interval is due."""
        with self._lock:
            state = self._snapshot_locked()
            due = force or self._observations >= self._summary_every
            if due and not self._closed:
                self._emit_summary_locked(state)
                self._observations = 0
                state = self._snapshot_locked()
            return state

    def snapshot(self) -> Mapping[str, Any]:
        """Returns a detached diagnostic state, including ring bounds."""
        with self._lock:
            return self._snapshot_locked()

    def flush(self) -> bool:
        """Drains admitted diagnostic records through the writer."""
        return self._writer.flush()

    def export(self, path: str | PathLike[str]) -> bool:
        """Atomically replaces a diagnostic snapshot without raising."""
        try:
            payload = dict(self.snapshot())
            records = payload["records"]
            payload["records"] = [item.to_dict() for item in records]
            self.flush()
            target = Path(path)
            temporary = target.with_name(target.name + ".tmp")
            temporary.write_text(
                json.dumps(payload, sort_keys=True, allow_nan=False),
                encoding="utf-8",
            )
            temporary.replace(target)
            return True
        except Exception:  # noqa: BLE001 - diagnostic isolation
            with self._lock:
                self._export_failures += 1
            return False

    def close(self) -> None:
        """Closes diagnostic resources once; repeated calls are harmless."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._writer.close()

    def _accept(self) -> bool:
        if self._closed:
            self._records_after_close += 1
            return False
        return True

    def _observe(self) -> None:
        self._observations += 1
        due = self._observations >= self._summary_every
        if due:
            self._emit_summary_locked(self._snapshot_locked())
            self._observations = 0

    def _emit(self, record: Record) -> int:
        stamped = self._ring.append(record)
        self._writer.submit((stamped,))
        return stamped.seq

    def _emit_summary_locked(self, state: Mapping[str, Any]) -> None:
        summary = {
            key: value for key, value in state.items() if key != "records"
        }
        self._emit(Record("summary", "telemetry.summary", fields=tuple(
            summary.items(),
        )))

    def _snapshot_locked(self) -> dict[str, Any]:
        ring = self._ring.snapshot()
        return {
            "records": ring.records,
            "first_seq": ring.first_seq,
            "last_seq": ring.last_seq,
            "next_seq": ring.next_seq,
            "ring_dropped_count": ring.dropped_count,
            "writer_dropped_count": self._writer.dropped_count,
            "sink_failure_count": self._writer.failure_count,
            "export_failure_count": self._export_failures,
            "aggregation_overflow_count": (
                self._aggregates.overflow_count
            ),
            "invalid_scalar_count": self._aggregates.invalid_count,
            "records_after_close": self._records_after_close,
            "event_count": self._event_count,
            "scalar_count": self._scalar_count,
            "trace": self._trace,
            "closed": self._closed,
            "aggregates": self._aggregates.snapshot(),
        }
