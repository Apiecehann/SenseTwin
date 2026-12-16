"""Bounded per-pair onset and one-capture motion-lookahead state."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from .automatic_contact_impact_macro import measured_closing_speed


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


def awaiting_closing_evidence(candidate, policy):
    """Identify strength that only lacks same-macro directed closing."""
    return (candidate.rise_impulse_ns >= policy.impact_normal_impulse_ns
            and candidate.peak_force_n >= policy.impact_peak_force_n
            and measured_closing_speed(candidate)
            < policy.impact_closing_speed_m_s)


def pending_macro_candidate(row, candidates, policy):
    """Complete one retained onset from a later same-macro shape-pair run."""
    first = next((item for item in row.impact_candidates
                  if awaiting_closing_evidence(item, policy)), None)
    if first is None or first.macro_release_s is None:
        return None
    later = next((item for item in candidates
                  if item.shape_pair == first.shape_pair
                  and item.first_contact_s <= first.macro_release_s + 1e-12),
                 None)
    return None if later is None else _merge_macro_evidence(first, later)


def _merge_macro_evidence(first, later):
    from dataclasses import replace

    impulses = (first.momentum_impulse_ns, later.momentum_impulse_ns)
    momentum = (None if any(item is None for item in impulses)
                else sum(impulses))
    releases = (first.macro_release_s, later.macro_release_s)
    release = max(item for item in releases if item is not None)
    return replace(
        first,
        closing_speed_m_s=max(measured_closing_speed(first),
                              measured_closing_speed(later)),
        momentum_impulse_ns=momentum, macro_release_s=release)


def flush_pending(detector):
    """Emit retained onsets after the final capture, without new evidence."""
    for state in detector.states.values():
        pending = state.pending
        if pending is not None and pending.row.impact_candidates:
            batch = SimpleNamespace(sample_index=pending.sample_index)
            detector._push(state, pending.row, batch)
            state.pending = None
