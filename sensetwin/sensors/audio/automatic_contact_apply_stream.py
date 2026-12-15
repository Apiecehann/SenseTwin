"""Bounded window coordinator for streaming automatic-contact application."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .automatic_contact_acoustics import (
    _Track, continuous_friction_sources,
    derive_independent_automatic_contact_acoustics,
)
from .automatic_contact_apply import resolve_registry
from .automatic_contact_friction_stream import chunk_from_window
from .automatic_contact_impact_stream import MotionImpactDetector
from .automatic_contact_poses import event_time_aliases
from .automatic_contact_ports import AutomaticContactPortContext
from .automatic_contact_stream import (
    audio_origin, audio_window, observed_start, observed_stop,
)
from .automatic_contact_timeline import derive_automatic_contact_timeline

@dataclass(frozen=True)
class AppliedWindow:
    """One bounded observation and its core-only generated outputs."""

    start_sample: int
    stop_sample: int
    pre_roll_start_sample: int
    tail_stop_sample: int
    observation: object
    events: tuple
    friction_chunks: tuple
    window: object
    batches: tuple
    diagnostics: dict
    metrics: dict


class _WindowEvents:
    def __init__(self):
        self.records = []

    def append(self, record):
        if record.payload["kind"] in ("impact", "push_onset"):
            self.records.append(record)


class StreamingApplyTransformer:
    """Apply persistent contact state to sequential bounded windows."""

    def __init__(self, observation_reader, contact_reader, event_sink,
                 friction_sink):
        self.observation_reader = observation_reader
        self.contact_reader = contact_reader
        self.event_sink = event_sink
        self.friction_sink = friction_sink
        self.core_s = getattr(contact_reader, "core_s", 1.0)
        self.pre_roll_s = getattr(contact_reader, "pre_roll_s", 0.0)
        self.tail_s = getattr(contact_reader, "tail_s", 0.0)
        self.detector = None
        self.tracks = {}
        self.first = True
        self.metrics = dict.fromkeys((
            "captured_work_j", "allowance_work_j", "active_friction_samples",
            "push_onset_count", "motion_unknown_count"), 0.0)
        self._unknown_total = 0
        self._audio_origin = None

    def iter_windows(self):
        observations = iter(self.observation_reader.iter_windows())
        pending = next(observations, None)
        for window in self.contact_reader.iter_windows():
            pending = self._align(pending, observations, window)
            applied = self._apply(window, pending)
            pending = self._next_observation(pending, observations)
            yield applied

    def _align(self, pending, observations, window):
        start_s = window.start_sample * window.batches[0].duration_s
        while pending is not None and observed_stop(pending) <= start_s:
            pending = next(observations, None)
        if pending is None or observed_start(pending) > start_s:
            raise ValueError("observation window does not cover contact core")
        return pending

    def _next_observation(self, pending, observations):
        if observed_stop(pending) <= self._stop_s:
            return next(observations, None)
        return pending

    def _apply(self, window, observed):
        from .automatic_contact_apply import (
            _authored_holds, _authored_supports, _hold, _local_supports,
            _objects, _preloads, _support,
        )
        self._stop = window.stop_sample
        observation = observed.observation
        objects = _objects(observation)
        batches = self._core_batches(window)
        self._stop_s = window.stop_sample * batches[0].duration_s
        registry = resolve_registry(self.contact_reader.cfg, batches)
        policy = self.contact_reader.manifest["policy"]
        ports = AutomaticContactPortContext(objects, policy)
        events = _WindowEvents()
        if self.detector is None:
            self.detector = MotionImpactDetector(
                objects, registry, policy, events, port_context=ports)
        else:
            self.detector.sink = events
        acoustics = derive_independent_automatic_contact_acoustics(
            objects, batches, registry, policy,
            port_context=ports, impact_sink=events, detector=self.detector,
            tracks=self.tracks, close_sustained=False)
        generated = tuple(record.payload["event"]
                          for record in events.records
                          if record.payload["kind"] == "impact")
        merged = _merge_events(observation.events, generated)
        if self._audio_origin is None:
            self._audio_origin = audio_origin(window, batches, observed)
        audible = audio_window(
            window, batches, observed, self._audio_origin)
        chunks = self._chunks(audible, batches, acoustics)
        self._metrics(events.records, chunks, acoustics)
        changed = self._observation(
            observation, acoustics, merged, batches, registry, policy,
            objects, ports, window)
        self._write(events.records, chunks)
        return AppliedWindow(
            audible.start_sample, audible.stop_sample,
            audible.pre_roll_start_sample, audible.tail_stop_sample,
            changed, merged, chunks, window, window.batches,
            acoustics.diagnostics, dict(self.metrics))
    def _metrics(self, events, chunks, acoustics):
        from .automatic_contact_friction_stream import activity_metrics
        rows = tuple(row for chunk in chunks for row in chunk.rows)
        measured = activity_metrics(rows)
        for name in ("captured_work_j", "allowance_work_j"):
            self.metrics[name] += measured[name]
        self.metrics["active_friction_samples"] += measured["active_samples"]
        self.metrics["push_onset_count"] += sum(
            event.payload["kind"] == "push_onset" for event in events)
        unknown = self.detector.diagnostics
        total = unknown.left_truncated_motion + unknown.motion_unknown_members
        self.metrics["motion_unknown_count"] = total - self._unknown_total
        self._unknown_total = total

    def _write(self, events, chunks):
        for event in events:
            self.event_sink.write_event(event)
        for chunk in chunks:
            self.friction_sink.write_chunk(chunk)

    def _core_batches(self, window):
        start = window.pre_roll_start_sample if self.first else (
            window.start_sample)
        self.first = False
        return tuple(batch for batch in window.batches
                     if start <= batch.sample_index < window.stop_sample)

    def _chunks(self, window, batches, acoustics):
        if not batches:
            return ()
        start = batches[0].time_s - batches[0].duration_s
        stop = batches[-1].time_s
        rows = _core_rows(acoustics.friction_sources, start, stop)
        groups = {}
        for row in rows:
            groups.setdefault(row.source_id, []).append(row)
        return tuple(chunk_from_window(window, rows)
                     for _, rows in sorted(groups.items()))

    def _observation(self, observation, acoustics, events, batches,
                     registry, policy, objects, ports, window):
        from .automatic_contact_apply import (
            _authored_holds, _authored_supports, _hold, _preloads, _support,
        )
        _reject_mixed_authored_friction(observation)
        times = [event.time_s for event in events]
        aliases = event_time_aliases(acoustics, batches)
        timeline = derive_automatic_contact_timeline(
            objects, window.batches, registry, times, policy,
            port_context=ports, event_aliases=aliases)
        start, stop = _sample_times(batches)
        spans = tuple(span for span in timeline.spans
                      if start <= span.start_s < stop)
        auto = tuple(_hold(span) for span in spans if span.kind == "hold")
        supports = tuple(_support(span) for span in spans
                         if span.kind == "support")
        diagnostics = {"authored_duplicates": [], "support_duplicates": [],
                       "telemetry_replaced": 0}
        holds = _authored_holds(observation.group_holds, auto, diagnostics)
        kept = _authored_supports(
            objects, observation.group_supports, supports, diagnostics)
        allowed = {support.port for support in kept}
        preloads, support_preloads = _preloads(timeline, allowed)
        core_preloads = tuple(item for item in preloads
                              if start <= item.window_end_s < stop)
        return replace(
            observation, events=events, group_holds=holds,
            group_supports=kept,
            group_preloads=_core_preloads(
                observation.group_preloads, core_preloads),
            group_support_preloads=_core_preloads(
                observation.group_support_preloads, support_preloads),
            friction_sources=observation.friction_sources
            + continuous_friction_sources(acoustics.friction_sources))


def _sample_times(batches):
    if not batches:
        return 0.0, 0.0
    return (batches[0].time_s - batches[0].duration_s,
            batches[-1].time_s)


def _core_rows(rows, start, stop):
    for row in rows:
        if row.end_s > start and row.start_s < stop:
            yield row


def _core_preloads(existing, generated):
    return tuple(item for item in existing
                 if getattr(item, "source", None) != "telemetry") + generated


def _reject_mixed_authored_friction(observation):
    if not observation.friction_sources:
        return
    if any(event.contact is not None
           and event.contact.source == "authored"
           for event in observation.events):
        raise ValueError("authored events cannot mix with measured friction")


def _merge_events(authored, generated):
    """Linear stable merge; measured unique matches replace authored rows."""
    left = tuple(sorted(authored, key=lambda event: event.time_s))
    right = tuple(sorted(generated, key=lambda event: event.time_s))
    return _merge_step(left, right, 0, 0, [])


def _merge_step(left, right, first, second, merged):
    while first < len(left) or second < len(right):
        if _take_authored(left, right, first, second):
            merged.append(left[first])
            first += 1
            continue
        first, second = _merge_group(left, right, first, second, merged)
    return tuple(merged)


def _merge_group(left, right, first, second, merged):
    stop = _group_stop(right, second)
    group = right[second:stop]
    matched = _unique_match(left, first, group)
    merged.extend(group if matched is None else (matched,))
    first += int(matched is not None)
    return first, stop


def _take_authored(left, right, first, second):
    if second >= len(right):
        return True
    return first < len(left) and left[first].time_s < right[second].time_s


def _group_stop(events, start):
    stop = start + 1
    while stop < len(events) and events[stop].time_s == events[start].time_s:
        stop += 1
    return stop


def _unique_match(authored, first, generated):
    if first >= len(authored) or len(generated) != 1:
        return None
    event, candidate = authored[first], generated[0]
    return _match_event(event, candidate)


def _match_event(event, candidate):
    if not _same_pair(event, candidate):
        return None
    if not _within_contact(event, candidate):
        return None
    return candidate


def _same_pair(event, candidate):
    left = event.contact
    right = candidate.contact
    if left is None or right is None:
        return False
    return tuple(sorted((left.port_a, left.port_b))) == tuple(
        sorted((right.port_a, right.port_b)))


def _within_contact(event, candidate):
    end = candidate.time_s + candidate.contact.duration_s + 1e-12
    return event.time_s <= end
