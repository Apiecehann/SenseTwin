"""Bounded per-pair onset and one-capture motion-lookahead state."""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

from .automatic_contact_impact_macro import (
    closing_evidence, measured_closing_speed, qualification_impulse_ns,
    qualification_peak_force_n,
)
from .automatic_contact_impact_motion import (
    measured_passive_momentum, momentum_matches,
)


@dataclass
class ImpactPairState:
    """One canonical pair's consumed onset and pending motion capture."""

    pending: ImpactPending | None = None
    onset_row: object | None = None
    latch: str | None = None
    release_s: float | None = None
    absent_since: float | None = None
    last_release_s: float | None = None

    def reset(self, release_s):
        self.last_release_s = release_s
        self.latch = None
        self.release_s = None
        self.pending = None
        self.onset_row = None

    def resume(self, row):
        release = self.release_s
        if release is None:
            return
        if row.start_s < release:
            self.release_s = None
            return
        self.last_release_s = release
        self.latch = None
        self.release_s = None
        self.pending = None


@dataclass(frozen=True)
class ImpactPending:
    """The original onset row and its single retained motion capture."""

    sample_index: int
    motion: object
    row: object
    release_s: float


def awaiting_macro_evidence(candidate, policy):
    """Identify a positive onset that may gain same-macro evidence."""
    return (candidate.first_impulse_ns > 0.0
            and _missing_macro_evidence(candidate, policy))


def awaiting_capture_candidate(row, candidate, policy):
    """Defer only the last candidate; later same-capture runs stay ordered."""
    last = row.impact_candidates[-1]
    return (candidate.first_substep == last.first_substep
            and candidate.shape_pair == last.shape_pair
            and awaiting_macro_evidence(candidate, policy))


def _missing_macro_evidence(candidate, policy):
    return (qualification_impulse_ns(candidate)
            < policy.impact_normal_impulse_ns
            or qualification_peak_force_n(candidate)
            < policy.impact_peak_force_n
            or measured_closing_speed(candidate)
            < policy.impact_closing_speed_m_s)


def pending_macro_candidate(row, current, policy):
    """Complete one retained onset from a later same-macro shape-pair run."""
    first = next((item for item in row.impact_candidates
                  if awaiting_macro_evidence(item, policy)), None)
    if first is None or first.macro_release_s is None:
        return None
    later = next((item for item in current.impact_candidates
                  if item.shape_pair == first.shape_pair
                  and item.first_contact_s <= first.macro_release_s + 1e-12),
                 None)
    if later is None:
        return None
    confirmed = _confirmation_time(first, later, current, policy)
    return replace(_merge_macro_evidence(first, later), confirmed_s=confirmed)


def _confirmation_time(first, later, current, policy):
    dt = current.occupancy.substep_dt
    available = qualification_impulse_ns(first) + later.rise_impulse_ns
    if available < policy.impact_normal_impulse_ns:
        return current.start_s + current.last_offset * dt
    return later.first_contact_s + max(0.0, later.rise_duration_s - dt)


def _merge_macro_evidence(first, later):
    impulses = (first.momentum_impulse_ns, later.momentum_impulse_ns)
    momentum = (None if any(item is None for item in impulses)
                else sum(impulses))
    releases = (first.macro_release_s, later.macro_release_s)
    release = max(item for item in releases if item is not None)
    closing = max((closing_evidence(first), closing_evidence(later)),
                  key=lambda item: item[0])
    return replace(
        first,
        closing_speed_m_s=closing[0], closing_speed_source=closing[1],
        qualification_impulse_ns=(qualification_impulse_ns(first)
                                  + qualification_impulse_ns(later)),
        qualification_peak_force_n=max(qualification_peak_force_n(first),
                                       qualification_peak_force_n(later)),
        momentum_impulse_ns=momentum, macro_release_s=release)


def pending_motion(pending, row, motion, window_s):
    """Combine passive momentum only for a consecutive same-macro run."""
    later = _later_candidate(pending, row)
    if later is None:
        return pending.motion
    first = measured_passive_momentum(pending.row, pending.motion)
    second = measured_passive_momentum(row, motion)
    if first is None or not momentum_matches(later, row, motion, window_s):
        return pending.motion
    return pending.motion.with_measured_impulse(first + second)


def retained_row(row, candidate):
    """Retain completed closing evidence with the deferred original row."""
    if candidate is None or not getattr(row, "impact_candidates", ()):
        return row
    return replace(row, impact_candidates=tuple(
        candidate if _same_candidate(item, candidate) else item
        for item in row.impact_candidates))


def _same_candidate(item, candidate):
    return (item.first_substep == candidate.first_substep
            and item.shape_pair == candidate.shape_pair
            and item.port_a == candidate.port_a
            and item.port_b == candidate.port_b)


def row_release(row, separation_s):
    end = row.start_s + (row.last_offset + 1) * row.occupancy.substep_dt
    return end + separation_s


def _later_candidate(pending, row):
    shapes = {item.shape_pair for item in pending.row.impact_candidates}
    return next((item for item in row.impact_candidates
                 if item.shape_pair in shapes
                 and item.first_contact_s <= pending.release_s + 1.0e-12),
                None)


def flush_pending(detector):
    """Emit retained onsets after the final capture, without new evidence."""
    for state in detector.states.values():
        pending = state.pending
        if pending is not None and pending.row.impact_candidates:
            batch = SimpleNamespace(sample_index=pending.sample_index)
            detector._push(state, pending.row, batch)
            state.pending = None


def push_confirmation(row, batch):
    """A final flush has no later capture clock."""
    if not hasattr(batch, "duration_s"):
        return row.first_contact_s
    return max(row.first_contact_s, batch.time_s - batch.duration_s)
