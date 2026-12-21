"""Pair-local friction lifecycle adapted to bounded impact stream state."""
from dataclasses import dataclass

from .automatic_contact_friction_sources import (
    capture_rows, occupied_runs, prefix_rows, release_time, segment_change,
    slip_row, split_friction_rows, trailing_rows, zero_rows,
)
from .automatic_contact_impact_evidence import qualifies


@dataclass(frozen=True)
class AutomaticContactSustainedPair:
    source_id: str
    port_a: str
    port_b: str
    start_s: float
    end_s: float


@dataclass
class _Track:
    source_id: str
    state: str = "separated"
    segment: int = 0
    absent_s: float = 0.0
    low_s: float = 0.0
    last_occupied_s: float | None = None
    last_row: object | None = None
    frozen_row: object | None = None
    start_s: float | None = None
    release_s: float | None = None
    impact_emitted: bool = False


def advance_pair(track, row, batch, policy, rows, spans, bounds, active=None):
    active = track.state in ("candidate", "sustained") if active is None else (
        active)
    started = not active
    current = friction_rows(track, row, batch, policy, active)
    rows.extend(split_friction_rows(current, track, bounds, active))
    if track.state == "released" and (active or started):
        remember_span(track, spans, track.release_s)


def boundaries(track, row, policy):
    times = []
    if entry_boundary(track, row, policy):
        times.append(row.first_contact_s)
    if segment_change(track, row, policy):
        times.append(row.start_s)
        track.frozen_row = row
    _append_release(times, row, policy)
    return tuple(sorted(set(times)))


def _append_release(times, row, policy):
    release = internal_release(row, policy)
    if release is not None:
        times.append(release)


def entry_boundary(track, row, policy):
    if track.state in ("separated", "released"):
        return True
    return promotes(track, row, policy)


def promotes(track, row, policy):
    if track.state != "candidate" or track.impact_emitted:
        return False
    return bool(row.impact_candidates) and qualifies(
        row.impact_candidates[0], row, policy)


def internal_release(row, policy):
    runs = occupied_runs(row)
    for (_, end), (start, _) in zip(runs, runs[1:]):
        if start - end >= policy.macro_separation_s - 1.0e-12:
            return end + policy.macro_separation_s
    return None


def absent_tracks(tracks, mapped, batch, policy, rows, sustained, detector):
    unknown = getattr(detector, "unknown", ())
    for source_id in sorted(set(tracks) - set(mapped)):
        _absent_track(tracks[source_id], batch, policy, rows, sustained,
                      source_id in unknown)


def _absent_track(track, batch, policy, rows, sustained, unknown):
    if track.state not in ("candidate", "sustained"):
        return
    release = _release(track, batch, policy, unknown)
    end = release or batch.time_s
    rows.extend(zero_rows(track, batch.time_s - batch.duration_s, end))
    if release is not None:
        _release_track(track, release, sustained)


def _release(track, batch, policy, unknown):
    if unknown:
        track.absent_s = 0.
        return None
    return release_time(track, batch, policy)


def _release_track(track, release, sustained):
    track.release_s = release
    track.impact_emitted = False
    if track.state == "sustained":
        remember_span(track, sustained, release)
        track.state = "released"
    else:
        track.state = "separated"


def candidate_track(track, row):
    if not row.impact_candidates or track.state not in ("separated",
                                                        "released"):
        return
    track.segment += 1
    track.start_s = row.first_contact_s
    track.frozen_row = row
    track.state = "candidate"


def friction_rows(track, row, batch, policy, active):
    released = track.state == "released"
    track.last_row = row
    track.last_occupied_s = row.first_contact_s + row.occupied_duration_s
    track.absent_s = 0.0
    release = internal_release(row, policy) or _low_force_release(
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


def remember_span(track, sustained, end=None):
    if track.start_s is None:
        return
    sustained.append(AutomaticContactSustainedPair(
        track.source_id, track.last_row.port_a, track.last_row.port_b,
        track.start_s, (end, track.last_occupied_s)[end is None]))
