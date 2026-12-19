"""Bounded automatic-contact windows and sink protocols."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterator, Protocol

from .automatic_contact_stream_apply import ApplyManifest, run_streaming_apply

__all__ = ["ApplyManifest", "ContactBatchReader", "ContactWindow",
           "EventRecord", "EventSink", "FrictionChunk", "FrictionSink",
           "WindowReader", "run_streaming_apply"]


@dataclass(frozen=True, slots=True)
class ContactWindow:
    """A half-open sample window with bounded pre-roll and tail batches."""
    start_sample: int
    stop_sample: int
    pre_roll_start_sample: int
    tail_stop_sample: int
    batches: tuple
    chunk_index: int

    @property
    def core_start_sample(self) -> int:
        return self.start_sample

    @property
    def core_stop_sample(self) -> int:
        return self.stop_sample


@dataclass(frozen=True, slots=True)
class EventRecord:
    """One sequential event carrying only its measured window payload."""
    sample_index: int
    time_s: float
    chunk_id: str
    payload: dict


@dataclass(frozen=True, slots=True)
class FrictionChunk:
    """A bounded friction segment chunk in sequential sample order."""
    source_id: str
    segment_id: str
    chunk_index: int
    member_a: str
    member_b: str
    start_sample: int
    stop_sample: int
    rows: tuple


class EventSink(Protocol):
    def write_event(self, event: EventRecord) -> None:
        """Write or durably enqueue one event."""


class FrictionSink(Protocol):
    def write_chunk(self, chunk: FrictionChunk) -> None:
        """Write or durably enqueue one friction chunk."""


class ContactBatchReader:
    """Sequential reader; repeated calls reopen the underlying source."""

    def __init__(self, iterable):
        self._iterable = iterable

    def iter_batches(self) -> Iterator:
        """Yield one bounded batch at a time without retaining history."""
        return iter(self._iterable())


class WindowReader:
    """Group a sequential batch stream into fixed-capacity sample windows."""

    def __init__(self, reader: ContactBatchReader, core_s: float = 1.0,
                 pre_roll_s: float = 0.0, tail_s: float = 0.0,
                 max_batches: int = 64):
        _positive(core_s, "core_s")
        _nonnegative(pre_roll_s, "pre_roll_s")
        _nonnegative(tail_s, "tail_s")
        if not isinstance(max_batches, int) or max_batches <= 0:
            raise ValueError("max_batches must be a positive integer")
        self.reader = reader
        self.core_s = float(core_s)
        self.pre_roll_s = float(pre_roll_s)
        self.tail_s = float(tail_s)
        self.max_batches = max_batches

    def iter_windows(self) -> Iterator[ContactWindow]:
        """Scan once with O(max_batches) memory; intervals are half-open."""
        iterator = self.reader.iter_batches()
        first = next(iterator, None)
        if first is None:
            return
        yield from self._iterate(iterator, first)

    def _iterate(self, iterator, first):
        _positive(first.duration_s, "capture duration")
        pending = [first]
        start = 0
        shift = endpoint_shift(first)
        while True:
            self._fill(iterator, pending, start, shift)
            if not _has_core(pending, start, shift):
                return
            window = self._window(pending, start, shift)
            yield window
            start = window.stop_sample
            cutoff = boundary(window, start, shift) - self.pre_roll_s
            pending = [row for row in pending if row.time_s > cutoff + 1e-12]

    def _fill(self, iterator, pending, start, shift):
        while not self._complete(pending, start, shift):
            batch = next(iterator, None)
            if batch is None:
                return
            self._admit(batch, pending)

    def _admit(self, batch, pending):
        if pending and batch.sample_index == pending[-1].sample_index:
            return
        _positive(batch.duration_s, "capture duration")
        pending.append(batch)
        if len(pending) > self.max_batches:
            raise ValueError("contact window batch capacity exceeded")

    def _complete(self, pending, start, shift):
        stop = _core_end(pending, start, shift, self.core_s)
        if stop is None:
            return False
        return pending[-1].time_s >= stop.time_s + self.tail_s - 1e-12

    def _window(self, pending, start, shift):
        end = _core_end(pending, start, shift, self.core_s)
        end = pending[-1] if end is None else end
        first = max(0, pending[0].sample_index + shift - 1)
        return ContactWindow(
            start, end.sample_index + shift, first,
            pending[-1].sample_index + shift, tuple(pending),
            self.chunk_id(start))

    def chunk_id(self, sample: int) -> int:
        """Stable chunk identity from core start and fixed capacity."""
        return sample


def endpoint_shift(first):
    """Zero-based intervals end one boundary after their capture index."""
    return int(first.sample_index == 0 and first.time_s > 0)


def _has_core(pending, start, shift):
    return pending and pending[-1].sample_index + shift > start


def _core_end(pending, start, shift, duration):
    first = next((row for row in pending
                  if row.sample_index + shift > start), None)
    if first is None:
        return None
    target = first.time_s - first.duration_s + duration
    return next((row for row in pending if row.time_s >= target - 1e-12),
                None)


def boundary(window, index, shift):
    """Resolve a capture boundary using the preceding measured endpoint."""
    first = window.batches[0]
    if not hasattr(first, "time_s"):
        return index * first.duration_s
    return _measured_boundary(window, index, shift)


def _measured_boundary(window, index, shift):
    for row in window.batches:
        if row.sample_index + shift == index:
            return row.time_s
    return _edge_time(window, index, shift)


def _edge_time(window, index, shift):
    first = window.batches[0]
    if index < first.sample_index + shift:
        return max(0.0, first.time_s - first.duration_s)
    return window.batches[-1].time_s


def _positive(value, name):
    if not value > 0:
        raise ValueError(f"{name} must be positive")


def _nonnegative(value, name):
    if not value >= 0:
        raise ValueError(f"{name} must be nonnegative")


def audio_window(window, observed, shift):
    """Convert measured control boundaries to observation samples."""
    def tick(index):
        return observed_tick(observed, boundary(window, index, shift))

    return replace(
        window, start_sample=tick(window.start_sample),
        stop_sample=tick(window.stop_sample),
        pre_roll_start_sample=tick(window.pre_roll_start_sample),
        tail_stop_sample=tick(window.tail_stop_sample))


def observed_tick(window, time_s):
    return round(time_s * window.sample_rate)
