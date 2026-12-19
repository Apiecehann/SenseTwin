"""Bounded window coordinator for streaming automatic-contact application."""
from __future__ import annotations

from dataclasses import dataclass, replace
from .automatic_contact_acoustics import (
    continuous_friction_sources,
    derive_independent_automatic_contact_acoustics,
)
from .automatic_contact_apply import resolve_registry
from .automatic_contact_apply_validation import (
    core_preloads as _core_preloads,
    observation_duration as _observation_duration,
    row_overlaps as _row_overlaps,
    reject_mixed_authored_friction as _reject_mixed_authored_friction,
)
from .automatic_contact_event_merge import (
    WindowEvents as _WindowEvents, merge_events as _merge_events,
)
from .automatic_contact_derive_cache import DerivationCache
from .automatic_contact_friction_sources import (
    localize_continuous_friction_sources as localize_friction_sources,
)
from .automatic_contact_friction_stream import chunk_from_window
from .automatic_contact_impact_stream import MotionImpactDetector
from .automatic_contact_point_binding import BindingCursor
from .automatic_contact_point_context import with_context
from .automatic_contact_poses import event_time_aliases
from .automatic_contact_ports import AutomaticContactPortContext
from .automatic_contact_stream import (
    audio_window, boundary, endpoint_shift, observed_tick,
)
from .automatic_contact_timeline import derive_automatic_contact_timeline
from .automatic_contact_window_clock import (
    local_holds, local_supports, sample_times, shift_events, shift_holds,
    shift_preloads, shift_supports, window_offset)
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
        self._shift = 0
        self._pending_records = []
        self._activity_state = {"active": False, "release_left": 0.0}
        self._derivation_cache = DerivationCache()
        self._points = BindingCursor()
    def iter_windows(self):
        observations = iter(self.observation_reader.iter_windows())
        pending = next(observations, None)
        for window in self.contact_reader.iter_windows():
            if not self._within_observation(window):
                break
            pending = self._align(pending, observations, window)
            applied = self._apply(window, pending)
            pending = self._next_observation(pending, observations)
            yield applied

    def _within_observation(self, window):
        if getattr(self, "first", False):
            self._shift = endpoint_shift(window.batches[0])
        duration = _observation_duration(self.observation_reader)
        start_s = boundary(window, window.start_sample,
                           getattr(self, "_shift", 0))
        return start_s < duration - 1e-12

    def _align(self, pending, observations, window):
        start_s = boundary(window, window.start_sample, self._shift)
        pending = _skip_observations(pending, observations, start_s)
        if pending is None or pending.start_sample > observed_tick(
                pending, start_s):
            raise ValueError("observation window does not cover contact core")
        return pending

    def _next_observation(self, pending, observations):
        if pending.stop_sample <= observed_tick(pending, self._stop_s):
            return next(observations, None)
        return pending

    def _apply(self, window, observed, audible=None):
        from .automatic_contact_apply import _objects
        observation = observed.observation
        objects = _objects(observation)
        batches = self._core_batches(window)
        offset, self._stop_s = sample_times(batches)
        if audible is None:
            offset = window_offset(observed)
            self._stop_s = boundary(window, window.stop_sample, self._shift)
            audible = self._audible(window, observed)
        registry = resolve_registry(self.contact_reader.cfg, batches)
        policy = self.contact_reader.manifest["policy"]
        ports = AutomaticContactPortContext(objects, policy)
        events = _WindowEvents()
        events.records.extend(self._pending_records)
        self._pending_records = []
        self.detector = self._detector(
            objects, registry, policy, events, ports)
        acoustics = derive_independent_automatic_contact_acoustics(
            objects, batches, registry, policy,
            port_context=ports, impact_sink=events, detector=self.detector,
            tracks=self.tracks, close_sustained=False,
            mapping_cache=self._derivation_cache,
            substep_friction_block_size=getattr(
                self.contact_reader, "substep_friction_block_size", 1))
        self._defer_boundary_events(events, batches)
        generated = tuple(record.payload["event"]
                          for record in events.records
                          if record.payload["kind"] == "impact")
        acoustics = replace(acoustics, strikes=generated)
        authored = shift_events(observation.events, offset)
        merged = _merge_events(authored, generated)
        chunks = self._chunks(audible, batches, acoustics)
        self._metrics(events.records, chunks, acoustics)
        changed = self._observation(
            observed, acoustics, merged, batches, registry, policy,
            objects, ports, window, offset)
        self._write(events.records, chunks)
        return AppliedWindow(
            audible.start_sample, audible.stop_sample,
            audible.pre_roll_start_sample, audible.tail_stop_sample,
            changed, merged, chunks, window, window.batches,
            acoustics.diagnostics, dict(self.metrics))
    def _audible(self, window, observed):
        window = audio_window(window, observed, self._shift)
        stop = min(window.stop_sample, observed.stop_sample)
        tail = min(window.tail_stop_sample, observed.stop_sample)
        return replace(window, stop_sample=stop, tail_stop_sample=tail)
    def _metrics(self, events, chunks, acoustics):
        from .pbr_engine.render.statistical_friction_activity import (
            row_activity_metrics,
        )
        rows = tuple(row for chunk in chunks for row in chunk.rows)
        measured = row_activity_metrics(rows, state=self._activity_state)
        self._work_metrics(measured)
        self._event_metrics(events)
        self._unknown_metrics()
    def _detector(self, objects, registry, policy, events, ports):
        if self.detector is None:
            return MotionImpactDetector(
                objects, registry, policy, events, port_context=ports)
        self.detector.sink = events
        return self.detector
    def _work_metrics(self, measured):
        for name in ("captured_work_j", "allowance_work_j"):
            self.metrics[name] += measured[name]
        self.metrics["active_friction_samples"] += measured["active_samples"]

    def _event_metrics(self, events):
        self.metrics["push_onset_count"] += sum(
            event.payload["kind"] == "push_onset" for event in events)

    def _unknown_metrics(self):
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
        first = self.first
        start = window.pre_roll_start_sample if first else (
            window.start_sample + 1 - self._shift)
        self.first = False
        return tuple(batch for batch in window.batches
                     if start <= batch.sample_index
                     <= window.stop_sample - self._shift)

    def _defer_boundary_events(self, events, batches):
        start = batches[0].time_s - batches[0].duration_s
        stop = min(batches[-1].time_s + batches[-1].duration_s,
                   self._stop_s)
        current, pending = [], []
        for record in events.records:
            _partition_record(record, start, stop, current, pending)
        events.records[:] = current
        self._pending_records = pending

    def _chunks(self, window, batches, acoustics):
        if not batches:
            return ()
        start = batches[0].time_s - batches[0].duration_s
        stop = min(batches[-1].time_s + batches[-1].duration_s,
                   self._stop_s)
        rows = (row for row in acoustics.friction_sources
                if _row_overlaps(row, start, stop))
        groups = _row_groups(rows)
        return tuple(chunk_from_window(window, rows)
                     for _, rows in sorted(groups.items()))

    def _observation(self, observed, acoustics, events, batches,
                     registry, policy, objects, ports, window, offset):
        from .automatic_contact_apply import (
            _authored_holds, _authored_supports, _preloads,
        )
        observation = observed.observation
        _reject_mixed_authored_friction(observation)
        bindings = self._points.bind(
            batches, acoustics.friction_sources, self.contact_reader.manifest)
        bindings = with_context(bindings, batches, registry, policy, ports)
        times = list(map(lambda event: event.time_s, events))
        aliases = event_time_aliases(acoustics, batches)
        timeline = derive_automatic_contact_timeline(
            objects, window.batches, registry, times, policy,
            port_context=ports, event_aliases=aliases,
            evidence_cache=self._derivation_cache)
        start, stop = sample_times(batches)
        auto, supports = _timeline_tracks(timeline, start, stop)
        diagnostics = {"authored_duplicates": [], "support_duplicates": [],
                       "telemetry_replaced": 0}
        holds = _authored_holds(
            shift_holds(observation.group_holds, offset), auto, diagnostics)
        kept = _authored_supports(
            objects, shift_supports(observation.group_supports, offset),
            supports, diagnostics)
        allowed = {support.port for support in kept}
        preloads, support_preloads = _preloads(timeline, allowed)
        core_preloads = tuple(item for item in preloads
                              if start <= item.window_end_s < stop)
        return replace(
            observation, events=shift_events(events, -offset),
            group_auto_measured=True, point_bindings=bindings,
            group_holds=local_holds(
                holds, observation.duration_s, offset),
            group_supports=local_supports(
                kept, observation.duration_s, offset),
            group_preloads=shift_preloads(_core_preloads(
                shift_preloads(observation.group_preloads, offset),
                core_preloads), -offset),
            group_support_preloads=shift_preloads(_core_preloads(
                shift_preloads(observation.group_support_preloads, offset),
                support_preloads), -offset),
            friction_sources=observation.friction_sources
            + localize_friction_sources(
                continuous_friction_sources(acoustics.friction_sources),
                window_offset(observed)))


def _skip_observations(pending, observations, start_s):
    while pending is not None and pending.stop_sample <= observed_tick(
            pending, start_s):
        pending = next(observations, None)
    return pending


def _timeline_tracks(timeline, start, stop):
    from .automatic_contact_apply import _hold, _support

    spans = tuple(span for span in timeline.spans
                  if start <= span.start_s < stop)
    auto = tuple(_hold(span) for span in spans if span.kind == "hold")
    supports = tuple(_support(span) for span in spans
                     if span.kind == "support")
    return auto, supports


def _row_groups(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row.source_id, []).append(row)
    return groups

def _partition_record(record, start, stop, current, pending):
    time_s = record.time_s
    if time_s < start - 1.e-12:
        raise ValueError("contact confirmation predates unpublished audio")
    target = pending if time_s >= stop - 1.e-12 else current
    target.append(record)
