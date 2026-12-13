"""Derive offline contact evidence from control-step snapshots."""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
from .automatic_contact_geometry import dot
from .automatic_contact_mapping import (
    authored_ports, capture_evidence,
)
from .automatic_contact_model import (
    AutomaticContactSpan, AutomaticContactTimeline,
)
from .automatic_contact_poses import event_member_poses, event_port_positions
from .automatic_contact_preload import IncompletePreloadError, preload_window
from .automatic_contact_registry import diagnostics
from .automatic_contact_summary_evidence import summary_evidence_batch
from .automatic_contact_world import world_batch
@dataclass
class _Track:
    contact: object
    state: str = "candidate"
    candidate_s: float = 0.0
    absent_s: float = 0.0
    low_s: float = 0.0
    start_s: float | None = None
    normal_impulse: float = 0.0
    load_duration: float = 0.0
    candidate_impulse: float = 0.0
    @property
    def active(self):
        return self.state == "sustained"
def derive_automatic_contact_timeline(objects, batches, registry, event_times,
                                      policy, world: int = 0):
    """Produce automatic spans, atomic windows and sampled member poses."""
    captures = tuple(sorted((world_batch(batch, world) for batch in batches),
                            key=lambda batch: batch.time_s))
    ports = authored_ports(objects, policy)
    evidence, gaps, unknown = _evidence(captures, registry, ports, policy)
    _, spans, active_history = _lifecycle(evidence, policy, unknown)
    windows, rejected = _events(evidence, active_history, gaps, event_times,
                                policy, captures, registry, ports)
    first_keys = {contact.key for contact in evidence[0].contacts} if (
        evidence) else set()
    last_keys = {contact.key for contact in evidence[-1].contacts} if (
        evidence) else set()
    span_keys = {(span.kind, span.port_a, span.port_b, span.external_shape)
                 for span in spans}
    censored = bool(first_keys & span_keys), bool(last_keys & span_keys)
    poses = event_member_poses(captures, registry, event_times, policy,
                               rejected)
    report = replace(diagnostics(evidence), censored_start=censored[0],
                     censored_end=censored[1], rejected_events=rejected,
                     capture_gaps=gaps, compatibility_markers=tuple(sorted(
                         set().union(*(item.compatibility_markers
                                       for item in evidence)))))
    return AutomaticContactTimeline(tuple(spans),tuple(windows),poses,report)
def _evidence(captures, registry, ports, policy):
    evidence, gaps, unknown = [], [], []
    previous = None
    for batch in captures:
        gap = _gap(previous, batch)
        if gap is not None:
            gaps.append(gap)
        unknown.append(gap is not None)
        evidence_batch = summary_evidence_batch(batch)
        item = capture_evidence(
            evidence_batch, registry, ports, policy, previous)
        evidence.append(item)
        previous = item
    return tuple(evidence), tuple(gaps), tuple(unknown)
def _gap(previous, batch):
    if previous is None:
        return None
    before = previous.batch
    sequence_gap = (batch.sample_index != before.sample_index + 1
                    or batch.capture_sequence <= before.capture_sequence)
    time_gap = not math.isclose(
        batch.time_s, before.time_s + batch.duration_s,
        rel_tol=1.0e-9, abs_tol=1.0e-12)
    if sequence_gap or time_gap:
        return (before.time_s, batch.time_s)
    return None
def _lifecycle(evidence, policy, unknown):
    if not evidence:
        return {}, (), ()
    tracks, spans, active_history = {}, [], []
    for item, missing in zip(evidence, unknown):
        batch = item.batch
        _advance_capture(tracks, item, policy, missing, spans)
        active_history.append(_active(tracks))
    spans.extend(_open_spans(tracks, evidence[-1].batch.time_s))
    ordered = tuple(sorted(spans, key=lambda row: (
        row.start_s, row.end_s, row.kind, row.port_a, row.port_b)))
    return tracks, ordered, tuple(active_history)
def _open_spans(tracks, end):
    return [_span(track, end) for track in tracks.values()
            if track.active and end > track.start_s]
def _advance_capture(tracks, item, policy, missing, spans):
    batch = item.batch
    contacts = {contact.key: contact for contact in item.contacts}
    summary_mode = _summary_mode(item)
    unknown = missing or not item.complete
    _advance_missing(tracks, contacts, batch.duration_s, policy, unknown,
                     batch.time_s, spans, summary_mode)
    for key, contact in contacts.items():
        track = tracks.setdefault(key, _Track(contact))
        track.contact = contact
        _advance_present(track, item, policy, unknown, batch.time_s, spans)
        _close_or_integrate(track, contact, batch, spans)
def _summary_mode(item):
    return any(contact.normal_impulse_ns is not None
               for contact in item.contacts)
def _close_or_integrate(track, contact, batch, spans):
    if not track.active and track.start_s is not None:
        spans.append(_span(track, batch.time_s))
        track.start_s = None
    if track.active and batch.time_s > track.start_s:
        track.normal_impulse += _contact_impulse(contact, batch.duration_s)
        track.load_duration += batch.duration_s
def _contact_impulse(contact, dt):
    if contact.normal_impulse_ns is not None:
        return contact.normal_impulse_ns
    return _normal_force(contact) * dt
def _active(tracks): return tuple(k for k, t in tracks.items() if t.active)
def _advance_missing(tracks, contacts, dt, policy, unknown, now, spans,
                     summary_mode):
    for key in tuple(tracks):
        if key in contacts:
            continue
        _advance_absent(tracks[key], dt, policy, unknown, now, spans,
                        summary_mode)
def _advance_absent(track, dt, policy, unknown, now, spans, summary_mode):
    track.candidate_s, track.candidate_impulse = 0.0, 0.0
    if unknown:
        return
    track.absent_s += dt
    track.low_s += dt
    _release_if_due(track, _release_timers(policy, summary_mode), now, spans)
def _release_timers(policy, summary_mode):
    absence = policy.macro_separation_s if summary_mode else (
        policy.release_duration_s)
    return (absence, policy.release_duration_s)
def _release_if_due(track, timers, now, spans):
    if not track.active:
        return
    values = (track.absent_s, track.low_s)
    if not any(value >= threshold - 1e-12
               for value, threshold in zip(values, timers)):
        return
    spans.append(_span(track, now))
    track.state = "released"
    track.start_s = None
def _advance_present(track, item, policy, unknown, now, spans):
    track.absent_s = 0.0
    force = _normal_force(track.contact)
    if track.active:
        if track.contact.normal_impulse_ns is not None:
            _advance_summary_active(track, item, policy, now, spans)
        else:
            _advance_active(track, force, item.batch.duration_s, policy,
                            unknown)
        return
    _advance_candidate(track, force, item, policy, unknown)
def _advance_summary_active(track, item, policy, now, spans):
    if track.contact.absence_s >= policy.macro_separation_s - 1e-12:
        _close_summary(track, now, spans)
        return
    _accumulate_summary_low(track, item, policy)
    if track.low_s >= policy.release_duration_s - 1e-12:
        _close_summary(track, now, spans)
def _accumulate_summary_low(track, item, policy):
    if _normal_force(track.contact) >= policy.release_force_n:
        track.low_s = 0.0
        return
    track.low_s += item.batch.duration_s
def _close_summary(track, now, spans):
    spans.append(_span(track, now)); track.state = "released"
    track.start_s = None
def _advance_active(track, force, dt, policy, unknown):
    if force >= policy.release_force_n:
        track.low_s = 0.0
        return
    _accumulate_low(track, dt, unknown)
    track.state = "released" if _release_due(track, policy) else "sustained"
def _accumulate_low(track, dt, unknown):
    if not unknown:
        track.low_s += dt
def _release_due(track, policy):
    return track.low_s >= policy.release_duration_s - 1e-12
def _advance_candidate(track, force, item, policy, unknown):
    if unknown:
        track.candidate_s = 0.0
        track.candidate_impulse = 0.0
        return
    if not _candidate_eligible(track, force, item, policy):
        track.candidate_s = 0.0
        track.candidate_impulse = 0.0
        return
    track.candidate_s += item.batch.duration_s
    _accumulate_candidate(track)
    _maybe_promote(track, force, item, policy)
def _accumulate_candidate(track):
    impulse = track.contact.normal_impulse_ns
    if impulse is not None:
        track.candidate_impulse += impulse
def _candidate_eligible(track, force, item, policy):
    return (force >= policy.establish_force_n
            and not _too_fast(track, item, policy))
def _maybe_promote(track, force, item, policy):
    if track.candidate_s >= policy.min_duration_s - 1e-12:
        _promote(track, force, item.batch.time_s)
def _too_fast(track, item, policy):
    return track.contact.speed_m_s > policy.establish_speed_m_s
def _promote(track, force, time_s):
    track.state = "sustained"
    track.start_s = time_s
    track.low_s = 0.0
    track.normal_impulse = _promoted_impulse(track, force)
    track.load_duration = track.candidate_s
    if track.contact.normal_impulse_ns is not None:
        track.candidate_s = 0.0
        track.candidate_impulse = 0.0
def _promoted_impulse(track, force):
    if track.contact.normal_impulse_ns is not None:
        return track.candidate_impulse
    return force * track.candidate_s
def _normal_force(contact): return dot(contact.force, contact.normal)
def _span(track, end):
    contact = track.contact
    mean = (track.normal_impulse / track.load_duration
            if track.load_duration > 0 else 0.0)
    return AutomaticContactSpan(
        contact.key[0], contact.port_a.name,
        contact.port_b.name if contact.port_b else "", track.start_s, end,
        contact.normal, mean, contact.radius, contact.external_shape)
def _events(evidence, active_history, gaps, event_times, policy, captures,
            registry, ports):
    windows, rejected = [], []
    events = tuple(sorted(set(event_times)))
    cursor = 0
    for count in range(len(evidence) + 1):
        while _event_due(events, cursor, count, evidence):
            _dispatch_event(
                events[cursor], count, evidence, active_history, gaps,
                policy, windows, rejected, captures, registry, ports)
            cursor += 1
    return tuple(windows), tuple(rejected)
def _dispatch_event(event, count, evidence, active_history, gaps, policy,
                    windows, rejected, captures, registry, ports):
    active = _active_at(active_history, count)
    following = _active_at(active_history, count + 1)
    if _active_changed(active, following):
        rejected.append(event)
        return
    _event(evidence[:count], active, gaps, event, policy, windows, rejected,
           captures, registry, ports)
def _active_at(active_history, count):
    if count <= 0 or not active_history:
        return ()
    return active_history[min(count - 1, len(active_history) - 1)]


def _active_changed(active, following):
    return bool(active) and following != active
def _event_due(events, cursor, count, evidence):
    if cursor >= len(events):
        return False
    if count == len(evidence):
        return True
    return events[cursor] < evidence[count].batch.time_s - 1e-12
def _event(evidence, active, gaps, event, policy, windows, rejected,
           captures, registry, ports):
    if _in_gap(event, gaps):
        rejected.append(event)
        return
    if not active:
        return
    positions = _load_positions(event_port_positions(
        captures, registry, ports, policy, event), active)
    _try_window(evidence, active, event, policy, positions, windows, rejected)
def _try_window(evidence, active, event, policy, positions, windows, rejected):
    try:
        windows.append(preload_window(evidence, active, event, policy,
                                      positions))
    except IncompletePreloadError:
        rejected.append(event)
def _load_positions(positions, active):
    result = {}
    for key in active:
        result[key] = positions[_load_port(key)]
        result[_load_key(key)] = result[key]
    return result
def _load_port(key):
    return key[2] if key[0] == "hold" else key[1]
def _load_key(key):
    return (key[1], key[2]) if key[0] == "hold" else (key[1],)
def _in_gap(event, gaps):
    return any(start - 1e-12 <= event < end - 1e-12 for start, end in gaps)
