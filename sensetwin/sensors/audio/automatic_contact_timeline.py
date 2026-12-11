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
from .automatic_contact_world import world_batch


@dataclass
class _Track:
    contact: object
    state: str = "candidate"
    candidate_s: float = 0.0
    low_s: float = 0.0
    start_s: float | None = None
    normal_impulse: float = 0.0
    load_duration: float = 0.0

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
    censored_start = bool(first_keys & span_keys)
    censored_end = bool(last_keys & span_keys)
    poses = event_member_poses(
        captures, registry, event_times, policy, rejected)
    report = replace(diagnostics(evidence), censored_start=censored_start,
                     censored_end=censored_end, rejected_events=rejected,
                     capture_gaps=gaps)
    return AutomaticContactTimeline(tuple(spans), tuple(windows), poses, report)


def _evidence(captures, registry, ports, policy):
    evidence, gaps, unknown = [], [], []
    previous = None
    for batch in captures:
        gap = _gap(previous, batch)
        if gap is not None:
            gaps.append(gap)
        unknown.append(gap is not None)
        item = capture_evidence(batch, registry, ports, policy, previous)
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
    unknown = missing or not item.complete
    _advance_missing(tracks, contacts, batch.duration_s, policy, unknown,
                     batch.time_s, spans)
    for key, contact in contacts.items():
        track = tracks.setdefault(key, _Track(contact))
        track.contact = contact
        _advance_present(track, item, policy, unknown)
        _close_or_integrate(track, contact, batch, spans)


def _close_or_integrate(track, contact, batch, spans):
    if not track.active and track.start_s is not None:
        spans.append(_span(track, batch.time_s))
        track.start_s = None
    if track.active and batch.time_s > track.start_s:
        track.normal_impulse += _normal_force(contact) * batch.duration_s
        track.load_duration += batch.duration_s


def _active(tracks):
    return tuple(key for key, track in tracks.items() if track.active)


def _advance_missing(tracks, contacts, dt, policy, unknown, now, spans):
    for key in tuple(tracks):
        if key in contacts:
            continue
        _advance_absent(tracks[key], dt, policy, unknown, now, spans)


def _advance_absent(track, dt, policy, unknown, now, spans):
    track.candidate_s = 0.0
    if unknown:
        return
    track.low_s += dt
    _release_if_due(track, policy, now, spans)


def _release_if_due(track, policy, now, spans):
    if not track.active:
        return
    if track.low_s < policy.release_duration_s - 1e-12:
        return
    spans.append(_span(track, now))
    track.state = "released"
    track.start_s = None


def _advance_present(track, item, policy, unknown):
    force = _normal_force(track.contact)
    if track.active:
        _advance_active(track, force, item.batch.duration_s, policy, unknown)
        return
    _advance_candidate(track, force, item, policy, unknown)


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
        return
    if not _candidate_eligible(track, force, item, policy):
        track.candidate_s = 0.0
        return
    track.candidate_s += item.batch.duration_s
    _maybe_promote(track, force, item, policy)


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
    track.normal_impulse = force * track.candidate_s
    track.load_duration = track.candidate_s


def _normal_force(contact):
    return dot(contact.force, contact.normal)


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
            event = events[cursor]
            active = _active_at(active_history, count)
            _event(evidence[:count], active, gaps, event, policy,
                   windows, rejected, captures, registry, ports)
            cursor += 1
    return tuple(windows), tuple(rejected)


def _active_at(active_history, count):
    return active_history[count - 1] if count else ()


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
