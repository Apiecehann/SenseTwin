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
        pending = [first]
        index = 0
        while True:
            next(self._fill(iterator, pending, index), None)
            if not _has_core(pending, index):
                return
            yield self._window(pending, index)
            step = _step(pending)
            pending = self._carry(pending, index)
            index += int(self.core_s / step)

    def _fill(self, iterator, pending, index):
        for batch in iterator:
            if self._admit(batch, pending) and self._complete(
                    pending, index):
                yield batch
                return

    def _admit(self, batch, pending):
        if pending and _same_sample(batch, pending[-1]):
            return False
        pending.append(batch)
        if len(pending) > self.max_batches:
            raise ValueError("contact window batch capacity exceeded")
        return True

    def _complete(self, pending, index):
        step = _step(pending)
        stop = index + int(self.core_s / step)
        tail = stop + int(self.tail_s / step)
        return _sample(pending[-1]) >= tail - 1e-12 * max(1.0, tail)

    def _carry(self, pending, index):
        step = _step(pending)
        stop = index + int(self.core_s / step)
        count = int(self.pre_roll_s / step)
        first = max(0, stop - count)
        return [batch for batch in pending if first <= _sample(batch)]

    def _window(self, pending, index):
        step = _step(pending)
        stop = index + int(self.core_s / step)
        pre = max(0, index - int(self.pre_roll_s / step))
        tail = min(stop + int(self.tail_s / step),
                   _sample(pending[-1]) + 1)
        return ContactWindow(
            index, stop, pre, tail, tuple(pending), self.chunk_id(index))

    def chunk_id(self, sample: int) -> int:
        """Stable chunk identity from core start and fixed capacity."""
        return sample


def _sample(batch) -> int:
    return int(batch.sample_index)


def _step(pending) -> float:
    sampled = _sampled_step(pending)
    if sampled is not None:
        return sampled
    duration = float(getattr(pending[0], "duration_s", 0.0))
    if duration <= 0:
        raise ValueError("window batches need positive sample spacing")
    return duration


def _sampled_step(pending):
    if len(pending) <= 1:
        return None
    spacing = _sample(pending[1]) - _sample(pending[0])
    duration = float(pending[0].duration_s)
    return duration / spacing if spacing > 0 and duration > 0 else None


def _same_sample(first, second) -> bool:
    return first.sample_index == second.sample_index


def _has_core(pending, index):
    return any(_sample(batch) >= index for batch in pending)


def _positive(value, name):
    if not value > 0:
        raise ValueError(f"{name} must be positive")


def _nonnegative(value, name):
    if not value >= 0:
        raise ValueError(f"{name} must be nonnegative")


def audio_window(window, batches, observed, origin=None):
    """Convert control-step window bounds to the observation sample clock."""
    duration = float(batches[0].duration_s)
    sample_rate = float(observed.sample_rate)
    if origin is None:
        origin = observed.start_sample - window.start_sample * duration
        origin *= sample_rate
    return replace(
        window,
        start_sample=round(origin + window.start_sample * duration
                           * sample_rate),
        stop_sample=round(origin + window.stop_sample * duration
                          * sample_rate),
        pre_roll_start_sample=round(origin + window.pre_roll_start_sample
                                    * duration * sample_rate),
        tail_stop_sample=round(origin + window.tail_stop_sample * duration
                               * sample_rate))


def audio_origin(window, batches, observed):
    """Anchor the first contact core to the observation's audio clock."""
    scale = float(batches[0].duration_s) * float(observed.sample_rate)
    return observed.start_sample - window.start_sample * scale


def observed_start(window):
    return window.start_sample / window.sample_rate


def observed_stop(window):
    return window.stop_sample / window.sample_rate
