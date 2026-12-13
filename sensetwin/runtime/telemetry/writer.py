"""Bounded diagnostic queue with one ordered writer thread."""
from __future__ import annotations

from dataclasses import dataclass, field
from queue import Full, Queue
from threading import Event, Lock, Thread
from typing import Sequence

from sensetwin.runtime.telemetry.protocols import DiagnosticSink
from sensetwin.runtime.telemetry.records import Record


@dataclass(slots=True)
class _Work:
    records: tuple[Record, ...] = ()
    done: Event | None = None
    barrier: bool = False
    errors: list[BaseException] = field(default_factory=list)


class SingleWriter:
    """Serializes sink calls while keeping producer enqueue non-blocking."""

    def __init__(
        self,
        sink: DiagnosticSink,
        *,
        capacity: int = 1024,
        flush_timeout: float = 5.0,
    ) -> None:
        if capacity <= 0:
            raise ValueError("writer capacity must be positive")
        self._sink = sink
        self._queue: Queue[_Work | None] = Queue(maxsize=capacity)
        self._flush_timeout = flush_timeout
        self._lock = Lock()
        self._closed = False
        self._failure_count = 0
        self._dropped_count = 0
        self._thread = Thread(
            target=self._run,
            name="sensetwin-telemetry-writer",
            daemon=True,
        )
        self._thread.start()

    @property
    def dropped_count(self) -> int:
        """Records discarded because the bounded queue was full."""
        return self._dropped_count

    @property
    def failure_count(self) -> int:
        """Sink operations that failed after admission."""
        return self._failure_count

    def submit(self, records: Sequence[Record]) -> bool:
        """Admits a batch without waiting for storage."""
        with self._lock:
            if self._closed:
                return False
            try:
                self._queue.put_nowait(_Work(records=tuple(records)))
                return True
            except Full:
                self._dropped_count += len(records)
                return False

    def flush(self, timeout: float | None = None) -> bool:
        """Drains through a queue barrier and reports sink success."""
        done = Event()
        work = _Work(done=done, barrier=True)
        failures = self._failure_count
        if not self._enqueue(work):
            return False
        if not self._wait(done, timeout):
            return False
        return self._flush_succeeded(work, failures)

    def _wait(self, done: Event, timeout: float | None) -> bool:
        wait = self._flush_timeout if timeout is None else timeout
        return done.wait(wait)

    def _flush_succeeded(self, work: _Work, failures: int) -> bool:
        return not work.errors and self._failure_count == failures

    def close(self) -> None:
        """Drains admitted work and closes the sink once on its writer."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.flush()
        self._queue.put(None)
        self._thread.join()

    def _enqueue(self, work: _Work) -> bool:
        with self._lock:
            if self._closed:
                return False
            try:
                self._queue.put_nowait(work)
                return True
            except Full:
                return False

    def _run(self) -> None:
        while True:
            work = self._queue.get()
            if work is None:
                self._close_sink()
                return
            self._process(work)
            self._complete(work)

    def _complete(self, work: _Work) -> None:
        if work.barrier and work.done is not None:
            work.done.set()

    def _process(self, work: _Work) -> None:
        try:
            self._write(work)
            self._flush_sink(work)
        except Exception as exc:  # noqa: BLE001 - diagnostic isolation
            self._failure_count += 1
            work.errors.append(exc)

    def _write(self, work: _Work) -> None:
        if work.records:
            self._sink.write(work.records)

    def _flush_sink(self, work: _Work) -> None:
        if work.barrier:
            self._sink.flush()

    def _close_sink(self) -> None:
        self._flush_on_close()
        try:
            self._sink.close()
        except Exception:  # noqa: BLE001 - diagnostic isolation
            self._failure_count += 1

    def _flush_on_close(self) -> None:
        try:
            self._sink.flush()
        except Exception:  # noqa: BLE001 - diagnostic isolation
            self._failure_count += 1
