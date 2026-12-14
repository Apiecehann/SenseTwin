"""Independent pair-local impacts and current-geometry bilateral friction."""
from __future__ import annotations
from dataclasses import dataclass, field, replace

from .automatic_contact_acoustics_mapping import (
    map_summary_batch, material_hints, merge_automatic_contact_events,
)
from .automatic_contact_friction_sources import (
    capture_rows, continuous_friction_sources, occupied_runs, prefix_rows,
    release_time, segment_change, slip_row, split_friction_rows, tail_row,
    trailing_rows, zero_rows,
)
from .automatic_contact_impact_evidence import (
    censored_peak_force, qualifies, strike_event,
)
from .automatic_contact_world import world_batch

Vector = tuple[float, ...]


@dataclass(frozen=True)
class AutomaticContactFrictionSource:
    source_id: str; segment_id: str; world: int; shape0: int; shape1: int
    port_a: str; port_b: str; start_s: float; end_s: float
    sample_time_s: float; power_w: float; tangential_force_world_n: Vector
    slip_speed_m_s: float; slip_distance_m: float; position_world_m: Vector
    normal_world: Vector; normal_load_n: float; material_a: str
    material_b: str; occupied: bool; member_a_poses_xyzw: Vector
    member_b_poses_xyzw: Vector


@dataclass(frozen=True)
class AutomaticContactSustainedPair:
    source_id: str; port_a: str; port_b: str; start_s: float
    end_s: float


@dataclass(frozen=True)
class AutomaticContactAcoustics:
    strikes: tuple[DiscreteStrikeEvent, ...] = ()
    friction_sources: tuple[AutomaticContactFrictionSource, ...] = ()
    sustained_pairs: tuple[AutomaticContactSustainedPair, ...] = ()
    diagnostics: dict = field(default_factory=dict)


@dataclass
class _Track:
    source_id: str; state: str = "separated"; segment: int = 0
    absent_s: float = 0.0; low_s: float = 0.0
    last_occupied_s: float | None = None; last_row: object | None = None
    frozen_row: object | None = None; start_s: float | None = None
    release_s: float | None = None; impact_emitted: bool = False

def derive_independent_automatic_contact_acoustics(
        objects, batches, registry, policy, world: int = 0,
        port_context=None):
    captures = _captures(batches, world)
    diagnostics = {"unresolved_shapes": [], "ignored_contacts": [],
                   "unsupported_contacts": [], "generated_strikes": 0,
                   "friction_rows": 0, "suppressed_events": [],
                     "replaced_events": [], "ambiguous_events": [],
                     "censored_impacts": []}
    tracks, strikes, rows, sustained = {}, [], [], []
    for batch in captures:
        mapping = map_summary_batch(batch, objects, registry, policy,
                                    port_context=port_context)
        _merge_diagnostics(diagnostics, mapping)
        mapped = _material_rows(mapping.rows, objects)
        _absent_tracks(tracks, mapped, batch, policy, rows, sustained)
        for source_id in sorted(mapped):
            track = tracks.setdefault(source_id, _Track(source_id))
            row = mapped[source_id]
            boundaries = _boundaries(track, row, policy)
            _advance_pair(track, row, batch, policy, strikes,
                          rows, sustained, boundaries, diagnostics)
    return _acoustics(captures, tracks, strikes, rows, sustained, diagnostics)

def _captures(batches, world):
    captures = tuple(sorted((world_batch(batch, world) for batch in batches),
                            key=lambda batch: batch.time_s))
    present = any(item.pair_summaries or item.pair_impact_runs
                  for item in captures)
    return captures if present else ()
def _merge_diagnostics(diagnostics, mapping):
    for name in ("unresolved_shapes", "ignored_contacts",
                 "unsupported_contacts"):
        diagnostics[name] = sorted(set(
            diagnostics[name] + list(getattr(mapping, name))))
def _material_rows(rows, objects):
    grouped = {}
    for row in rows:
        grouped.setdefault(row.source_id, []).append(row)
    return {source_id: _member_row(group, objects)
            for source_id, group in grouped.items()}
def _member_row(rows, objects):
    row = min(rows, key=lambda item: (
        item.first_contact_s, item.start_s, item.key))
    a, b = material_hints(objects, row.port_a, row.port_b)
    candidates = tuple(sorted(
        (candidate for item in rows for candidate in item.impact_candidates),
        key=lambda item: (item.first_contact_s, item.port_a, item.port_b)))
    return replace(row, material_a=a, material_b=b,
                   impact_candidates=candidates)
def _acoustics(captures, tracks, strikes, rows, sustained, diagnostics):
    end = max((item.time_s for item in captures), default=0.0)
    for track in tracks.values():
        if track.state == "sustained" and track.start_s is not None:
            sustained.append(AutomaticContactSustainedPair(
                track.source_id, track.last_row.port_a, track.last_row.port_b,
                track.start_s, max(end, track.start_s + 1.0e-12)))
    diagnostics["generated_strikes"] = len(strikes)
    diagnostics["friction_rows"] = len(rows)
    return AutomaticContactAcoustics(
        tuple(sorted(strikes, key=lambda event: (
            event.time_s, event.contact.port_a,
            event.contact.port_b))), tuple(rows),
        tuple(sorted(sustained, key=lambda span: (
            span.start_s, span.end_s, span.port_a, span.port_b))), diagnostics)
def _advance_pair(track, row, batch, policy, strikes, rows, spans, bounds,
                  diagnostics):
    active = track.state in ("candidate", "sustained")
    started = not active
    strikes.extend(_present(track, row, policy, spans, diagnostics))
    current = _friction_rows(track, row, batch, policy, active)
    rows.extend(split_friction_rows(current, track, bounds, active))
    if track.state == "released" and (active or started):
        _remember_span(track, spans, track.release_s)

def _boundaries(track, row, policy):
    times = []
    if _entry_boundary(track, row, policy):
        times.append(row.first_contact_s)
    if segment_change(track, row, policy):
        times.append(row.start_s)
        track.frozen_row = row
    _append_release(times, row, policy)
    return tuple(sorted(set(times)))
def _append_release(times, row, policy):
    release = _internal_release(row, policy)
    if release is not None:
        times.append(release)
def _entry_boundary(track, row, policy):
    if track.state in ("separated", "released"):
        return True
    return _promotes(track, row, policy)

def _promotes(track, row, policy):
    if track.state != "candidate" or track.impact_emitted:
        return False
    return bool(row.impact_candidates) and qualifies(
        row.impact_candidates[0], row, policy)
def _internal_release(row, policy):
    runs = occupied_runs(row)
    for (_, end), (start, _) in zip(runs, runs[1:]):
        if start - end >= policy.macro_separation_s - 1.0e-12:
            return end + policy.macro_separation_s
    return None

def _absent_tracks(tracks, mapped, batch, policy, rows, sustained):
    for source_id in sorted(set(tracks) - set(mapped)):
        _absent_track(tracks[source_id], batch, policy, rows, sustained)

def _absent_track(track, batch, policy, rows, sustained):
    if track.state not in ("candidate", "sustained"):
        return
    release = release_time(track, batch, policy)
    end = release or batch.time_s
    rows.extend(zero_rows(track, batch.time_s - batch.duration_s, end))
    if release is not None:
        _release_track(track, release, sustained)

def _release_track(track, release, sustained):
    track.release_s = release
    track.impact_emitted = False
    if track.state == "sustained":
        _remember_span(track, sustained, release)
        track.state = "released"
    else:
        track.state = "separated"

def _present(track, row, policy, spans, diagnostics):
    events = []
    track.last_row = row
    entry_proven = track.state == "candidate"
    for candidate in row.impact_candidates:
        _candidate_release(track, candidate, spans)
        _start_candidate(track, candidate, row)
        event = _candidate_event(
            track, candidate, row, policy, diagnostics, entry_proven)
        if event is not None:
            events.append(event)
    return events

def _candidate_event(track, candidate, row, policy, diagnostics,
                     entry_proven):
    if _skip_candidate(track, candidate, row, policy):
        return None
    if censored_peak_force(candidate, policy, entry_proven):
        diagnostics["censored_impacts"].append(
            (row.source_id, candidate.first_contact_s))
        return None
    return _emit(track, candidate, row)

def _start_candidate(track, candidate, row):
    if track.state not in ("separated", "released"):
        return
    track.segment += 1
    track.start_s = candidate.first_contact_s
    track.frozen_row = row
    track.state = "candidate"

def _skip_candidate(track, candidate, row, policy):
    return track.impact_emitted or not qualifies(candidate, row, policy)

def _emit(track, candidate, row):
    track.impact_emitted = True
    track.state = "sustained"
    return strike_event(candidate, row)

def _candidate_release(track, candidate, spans):
    if candidate.release_after_s is None:
        return
    if track.state == "sustained":
        _remember_span(track, spans, candidate.release_after_s)
    track.release_s = candidate.release_after_s
    track.state = "released"
    track.impact_emitted = False

def _friction_rows(track, row, batch, policy, active):
    released = track.state == "released"
    track.last_row = row
    track.last_occupied_s = row.first_contact_s + row.occupied_duration_s
    track.absent_s = 0.0
    release = _internal_release(row, policy) or _low_force_release(
        track, row, policy)
    rows = capture_rows(track, row, release)
    occupied = [item.end_s for item in rows if item.occupied]
    if occupied:
        track.last_occupied_s = max(occupied)
    rows = prefix_rows(rows, track, row, active)
    rows.extend(trailing_rows(track, row, batch, policy, release))
    epsilon = policy.friction_slip_epsilon_m_s
    if track.state == "released" and not released:
        track.impact_emitted = False
    return tuple(slip_row(item, epsilon) for item in rows)

def _low_force_release(track, row, policy):
    if track.state != "sustained":
        return None
    if not _low_force(row, policy):
        track.low_s = 0.0
        return None
    previous = track.low_s
    track.low_s += row.occupied_duration_s
    return _low_release_time(track, row, policy, previous)

def _low_release_time(track, row, policy, previous):
    if track.low_s < policy.release_duration_s - 1.0e-12:
        return None
    elapsed = max(0.0, policy.release_duration_s - previous)
    return min(row.end_s, row.start_s + elapsed)

def _low_force(row, policy):
    load = row.normal_impulse_ns / max(row.occupied_duration_s, 1.0e-12)
    return load < policy.release_force_n

def _remember_span(track, sustained, end=None):
    if track.start_s is None:
        return
    sustained.append(AutomaticContactSustainedPair(
        track.source_id, track.last_row.port_a, track.last_row.port_b,
        track.start_s, (end, track.last_occupied_s)[end is None]))
