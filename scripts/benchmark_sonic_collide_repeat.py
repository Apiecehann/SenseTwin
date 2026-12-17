"""Bounded repetition of contact and observation artifacts on one clock."""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import is_dataclass, replace
import math

from sensetwin.learning.visualization.replay_audio import (
    open_observation_artifact,
)
from sensetwin.sensors.audio.automatic_contact_stream import (
    ContactBatchReader, WindowReader,
)


class RepeatingContacts:
    """Reopen a contact artifact for each bounded, absolute-time cycle."""

    def __init__(self, source, duration_s, *, source_duration_s,
                 core_s=1.0, pre_roll_s=2.0, tail_s=4.0):
        self.source = source
        self.path = source.path
        self.cfg = source.cfg
        self.manifest = source.manifest
        self.duration_s = float(duration_s)
        self.repeat_count, self.cycle_s = _cycles(
            duration_s, source_duration_s)
        first = next(source.iter_batches())
        self.period_samples = _sample_period(first.duration_s, self.cycle_s)
        self.target_samples = _sample_period(first.duration_s, duration_s)
        self.capture_span = _capture_span(source.manifest)
        self.core_s = float(core_s)
        self.pre_roll_s = float(pre_roll_s)
        self.tail_s = float(tail_s)
        batches = ContactBatchReader(self.iter_batches)
        self._windows = WindowReader(
            batches, core_s=core_s, pre_roll_s=pre_roll_s,
            tail_s=tail_s, max_batches=256)

    def iter_batches(self):
        """Shift sample, capture and time clocks without retaining batches."""
        for repeat in range(self.repeat_count):
            yield from self._repeat_batches(repeat)

    def _repeat_batches(self, repeat):
        sample_offset = repeat * self.period_samples
        time_offset = repeat * self.cycle_s
        sequence_offset = repeat * self.capture_span
        for batch in self._source_batches(repeat):
            shifted = replace(
                batch, sample_index=batch.sample_index + sample_offset,
                capture_sequence=(batch.capture_sequence + sequence_offset),
                time_s=batch.time_s + time_offset,
                pair_impact_runs=_shift_impacts(
                    batch.pair_impact_runs, sample_offset),
                member_motion=_shift_motion(batch.member_motion, time_offset))
            if shifted.time_s > self.duration_s + 1e-12:
                break
            yield shifted

    def _source_batches(self, repeat):
        with _closing_batches(self.source) as batches:
            yield from _cycle_batches(batches, repeat, self.cycle_s)

    def iter_windows(self):
        """Yield repeated windows, clipping the final core to the target."""
        for window in self._windows.iter_windows():
            if window.start_sample >= self.target_samples:
                break
            yield _clip_contact_window(window, self.target_samples)


class RepeatingObservation:
    """Repeat local observation windows with absolute sample bounds."""

    def __init__(self, source, duration_s, cycle_s, repeat_count):
        self.source = source
        self.path = source.path
        self.scene = source.scene
        self.sample_rate = float(source.sample_rate)
        self.channel_count = int(source.channel_count)
        self.core_s = float(source.core_s)
        self.pre_roll_s = float(source.pre_roll_s)
        self.tail_s = float(source.tail_s)
        self.duration_s = float(duration_s)
        self.cycle_s = float(cycle_s)
        self.repeat_count = int(repeat_count)
        self.n_samples = _audio_samples(duration_s, self.sample_rate)

    def iter_windows(self):
        """Reopen later cycles so monotonic read guards reset per artifact."""
        for repeat in range(self.repeat_count):
            reader = self._reader(repeat)
            try:
                yield from self._reader_windows(reader, repeat)
            finally:
                if reader is not self.source:
                    reader.close()

    def _reader(self, repeat):
        if repeat == 0:
            return self.source
        return open_observation_artifact(
            self.path, core_s=self.core_s, pre_roll_s=self.pre_roll_s,
            tail_s=self.tail_s)

    def _reader_windows(self, reader, repeat):
        offset = round(repeat * self.cycle_s * self.sample_rate)
        cycle_stop = round((repeat + 1) * self.cycle_s * self.sample_rate)
        cycle_stop = min(cycle_stop, self.n_samples)
        for window in reader.iter_windows():
            start = offset + window.start_sample
            if start >= cycle_stop:
                break
            stop = min(offset + window.stop_sample, cycle_stop)
            yield _shift_window(window, offset, stop, self.n_samples)


def repeat_artifact_readers(contacts, observation, duration_s):
    """Build bounded adapters and scalar repetition provenance."""
    _positive_duration(duration_s)
    source_s = _source_duration(observation)
    repeats, cycle_s = _cycles(duration_s, source_s)
    repeated_contacts = RepeatingContacts(
        contacts, duration_s, source_duration_s=source_s,
        core_s=observation.core_s,
        pre_roll_s=observation.pre_roll_s, tail_s=observation.tail_s)
    repeated_observation = RepeatingObservation(
        observation, duration_s, cycle_s, repeats)
    metadata = {
        "requested_duration_s": float(duration_s),
        "source_duration_s": source_s, "cycle_duration_s": cycle_s,
        "repeat_count": repeats,
        "sample_count": repeated_observation.n_samples,
        "contact_period_samples": repeated_contacts.period_samples,
    }
    return repeated_contacts, repeated_observation, metadata


def _source_duration(source):
    duration = float(source.n_samples) / float(source.sample_rate)
    _positive_duration(duration)
    return duration


def _positive_duration(value):
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("bounded apply duration must be finite and positive")


def _cycles(duration_s, source_s):
    repeats = max(1, math.ceil(duration_s / source_s - 1e-12))
    return repeats, float(duration_s) / repeats


def _sample_period(batch_s, duration_s):
    samples = duration_s / batch_s
    rounded = round(samples)
    if not math.isclose(samples, rounded, abs_tol=1e-9):
        raise ValueError("duration must align with the contact sample clock")
    return int(rounded)


def _audio_samples(duration_s, sample_rate):
    samples = duration_s * sample_rate
    rounded = round(samples)
    if not math.isclose(samples, rounded, abs_tol=1e-9):
        raise ValueError("duration must contain a whole audio sample")
    return int(rounded)


def _capture_span(manifest):
    first = int(manifest["first_capture_sequence"])
    last = int(manifest["last_capture_sequence"])
    if last < first:
        raise ValueError("contact capture sequence endpoints are invalid")
    return last - first + 1


def _skip_source_batch(index, repeat):
    return repeat and index == 0


def _cycle_batches(batches, repeat, cycle_s):
    for batch in _unskipped_batches(batches, repeat):
        if batch.time_s > cycle_s + 1e-12:
            break
        yield batch


def _unskipped_batches(batches, repeat):
    for index, batch in enumerate(batches):
        if not _skip_source_batch(index, repeat):
            yield batch


@contextmanager
def _closing_batches(source):
    batches = source.iter_batches()
    try:
        yield batches
    finally:
        close = getattr(batches, "close", None)
        if close is not None:
            close()


def _clip_contact_window(window, target_samples):
    stop = min(window.stop_sample, target_samples)
    tail = min(window.tail_stop_sample, target_samples)
    return replace(window, stop_sample=stop, tail_stop_sample=tail)


def _shift_impacts(runs, sample_offset):
    return tuple(replace(run, sample_index=run.sample_index + sample_offset)
                 for run in runs)


def _shift_motion(motion, time_offset):
    if motion is None:
        return None
    if isinstance(motion, dict):
        return _shift_motion_dict(motion, time_offset)
    members = tuple(replace(item, time_s=item.time_s + time_offset)
                    for item in motion.members)
    return replace(motion, time_s=motion.time_s + time_offset,
                   members=members)


def _shift_motion_dict(motion, time_offset):
    shifted = dict(motion)
    shifted["time_s"] += time_offset
    shifted["members"] = tuple(
        {**item, "time_s": item["time_s"] + time_offset}
        for item in motion["members"])
    return shifted


def _shift_window(window, offset, stop, target_samples):
    if is_dataclass(window):
        return replace(
            window, start_sample=offset + window.start_sample,
            stop_sample=stop,
            pre_roll_start_sample=offset + window.pre_roll_start_sample,
            tail_stop_sample=min(offset + window.tail_stop_sample,
                                 target_samples))
    shifted = copy(window)
    shifted.start_sample = offset + window.start_sample
    shifted.stop_sample = stop
    shifted.pre_roll_start_sample = offset + window.pre_roll_start_sample
    shifted.tail_stop_sample = min(offset + window.tail_stop_sample,
                                   target_samples)
    return shifted
