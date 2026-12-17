"""Bounded motion-first impact confirmation with one-capture lookahead."""
from __future__ import annotations

from collections import deque

from .automatic_contact_acoustics_mapping import map_summary_batch
from .automatic_contact_impact_closing import precontact_closing
from .automatic_contact_impact_diagnostics import (
    DIAGNOSTIC_CAPACITY, ImpactStreamDiagnostics)
from .automatic_contact_impact_evidence import qualifies, strike_event
from .automatic_contact_impact_onset import (
    ImpactPairState, ImpactPending, awaiting_capture_candidate, flush_pending,
    pending_macro_candidate, pending_motion, retained_row, row_release)
from .automatic_contact_impact_motion import (
    MotionView, batch_motion, has_contact, known_motion, member_roles,
    momentum_matches, pair_motion, pair_roles, telemetry,
)
from .automatic_contact_impact_witness import (
    SilentMotionWitness, select_detector_world, unloaded_motion_witnesses,
)


class MotionImpactDetector:
    """Consume ordered captures and emit one record per confirmed event."""

    def __init__(self, objects, registry, policy, sink=None,
                 port_context=None, motion_initialized=False):
        self.objects = tuple(objects)
        self._passive, self._static, self._actuated = member_roles(
            self.objects)
        self.registry = registry
        self.policy = policy
        self.sink = sink
        self.port_context = port_context
        self.states = {}
        self._world = None
        self.previous_poses = None
        self.motion_initialized = motion_initialized
        self.diagnostics = ImpactStreamDiagnostics()
        self._recent = deque(maxlen=DIAGNOSTIC_CAPACITY)

    def process(self, batch, mapping=None):
        """Consume one capture without retaining capture history."""
        motion = self._motion(batch)
        if mapping is None:
            mapping = map_summary_batch(
                batch, self.objects, self.registry, self.policy,
                port_context=self.port_context)
        self._note("mapping", (mapping.unresolved_shapes,
                               mapping.ignored_contacts,
                               mapping.unsupported_contacts))
        mapped = {row.source_id for row in mapping.rows}
        witnesses = tuple(row for row in unloaded_motion_witnesses(
            batch, self.objects, self.registry) if row.source_id not in mapped)
        select_detector_world(self, batch, mapping, witnesses)
        present = mapped | {row.source_id for row in witnesses}
        self._expire(batch.time_s, present)
        for row in mapping.rows + witnesses:
            self._observe(row, motion, batch)
        for source_id in set(self.states) - present:
            self._absent(source_id, batch)

    def finalize(self):
        """Flush a retained onset when no following capture can complete it."""
        flush_pending(self)

    def _motion(self, batch):
        motion = batch_motion(batch)
        unknown = sum(item.source == "unknown" for item in motion.members)
        if motion.source == "pose_fd":
            self._count_unknown(len(motion.members), "motion_unknown_members")
            return None
        return self._initialized_motion(motion, batch, unknown)

    def _initialized_motion(self, motion, batch, unknown):
        if not self.motion_initialized:
            self.motion_initialized = True
            self._count_unknown(len(motion.members), "left_truncated_motion")
            return None
        self._count_unknown(unknown, "motion_unknown_members")
        return MotionView(
            motion, self._passive, batch.time_s, static=self._static,
            actuated=self._actuated)

    def _observe(self, row, motion, batch):
        state = self.states.setdefault(row.source_id, ImpactPairState())
        state.resume(row)
        state.absent_since = None
        motion = self._take_pending(state, motion, batch, row)
        if row.impact_candidates:
            self._scan_candidates(state, row, row.impact_candidates, motion,
                                  batch)
        else:
            self._contact_motion(state, row, motion, batch)
        self._release(state, row, batch)
        state.onset_row = None

    def _take_pending(self, state, motion, batch, row):
        pending = state.pending
        state.pending = None
        if pending is None:
            return motion
        if pending.sample_index + 1 != self._sample(batch):
            self._finish_pending(state, pending, batch)
            return motion
        return self._consecutive_pending(state, pending, motion, batch, row)

    def _consecutive_pending(self, state, pending, motion, batch, row):
        if isinstance(pending.row, SilentMotionWitness) and pair_motion(
                row, motion):
            return motion
        self._bump("lookahead_used")
        if pending.release_s <= batch.time_s - batch.duration_s:
            self._finish_pending(state, pending, batch)
            return motion
        state.onset_row = pending.row
        return pending_motion(pending, row, motion, batch.duration_s)

    def _finish_pending(self, state, pending, batch):
        self._push(state, pending.row, batch)
        if pending.release_s <= batch.time_s - batch.duration_s:
            state.reset(pending.release_s)
        else:
            state.release_s = pending.release_s

    def _scan_candidates(self, state, row, candidates, motion, batch):
        if state.onset_row is not None:
            self._pending_impact(state, candidates, motion, batch)
        for candidate in candidates:
            self._candidate(state, row, candidate, motion, batch)
            self._macro_release(state, candidate, batch)

    def _pending_impact(self, state, candidates, motion, batch):
        if not getattr(state.onset_row, "impact_candidates", ()):
            return
        candidate = pending_macro_candidate(
            state.onset_row, candidates, self.policy)
        if candidate is None:
            self._push(state, state.onset_row, batch)
            return
        self._candidate(state, state.onset_row, candidate, motion, batch)
        self._macro_release(state, candidate, batch)

    def _can_await_macro(self, state, row, candidate, motion, batch):
        return (state.onset_row is None
                and awaiting_capture_candidate(row, candidate, self.policy)
                and pair_motion(row, motion)
                and "actuated" not in pair_roles(row, motion)
                and momentum_matches(
                    candidate, row, motion, batch.duration_s))

    def _candidate(self, state, row, candidate, motion, batch):
        candidate = precontact_closing(
            candidate, row, motion, batch.duration_s, self.policy)
        if state.latch is not None:
            self._reject("latched", row.source_id)
            return
        if not qualifies(candidate, row, self.policy):
            self._reject_strength(state, row, candidate, motion, batch)
            return
        self._gated_candidate(state, row, candidate, motion, batch)

    def _reject_strength(self, state, row, candidate, motion, batch):
        self._reject("contact_strength", row.source_id)
        if self._can_await_macro(state, row, candidate, motion, batch):
            self._defer(state, row, motion, self._sample(batch), candidate)
        if state.pending is None:
            self._push(state, row, batch)

    def _gated_candidate(self, state, row, candidate, motion, batch):
        moving = pair_motion(row, motion)
        if motion is None or not moving:
            if state.onset_row is None:
                self._defer(state, row, motion, self._sample(batch), candidate)
            self._reject("motion", row.source_id)
            self._push(state, row, batch)
            return False
        if not momentum_matches(candidate, row, motion, batch.duration_s):
            self._reject("momentum_residual", row.source_id)
            self._push(state, row, batch)
            return False
        self._emit_impact(state, row, candidate, motion, batch)
        return True

    def _emit_impact(self, state, row, candidate, motion, batch):
        state.latch = "impact"
        state.pending = None
        self._bump("impacts")
        payload = {"kind": "impact", "source_id": row.source_id,
                   "event": strike_event(candidate, row),
                   "telemetry": telemetry(row, motion)}
        self._write(batch, candidate.first_contact_s, payload)
        self._note("impact", row.source_id)

    def _defer(self, state, row, motion, sample_index, candidate=None):
        if motion is None or not pair_motion(row, motion):
            return
        if known_motion(motion.motion):
            row = retained_row(row, candidate)
            state.pending = ImpactPending(
                sample_index, motion, row, row_release(
                    row, self.policy.macro_separation_s))

    def _push(self, state, row, batch):
        row = state.onset_row or row
        if state.latch is not None or not has_contact(row):
            return
        state.latch = "push_onset"
        self._bump("push_onsets")
        payload = {"kind": "push_onset", "source_id": row.source_id,
                   "port_a": row.port_a, "port_b": row.port_b}
        self._write(batch, row.first_contact_s, payload)
        self._note("push_onset", row.source_id)

    def _contact_motion(self, state, row, motion, batch):
        if state.onset_row is not None and has_contact(state.onset_row):
            self._push(state, row, batch)
            return
        if pair_motion(row, motion):
            if state.latch != "impact":
                self._defer(state, row, motion, self._sample(batch))
            return
        self._push(state, row, batch)

    def _macro_release(self, state, candidate, batch):
        release = candidate.macro_release_s
        if release is None or release > batch.time_s:
            return
        state.latch = None
        state.release_s = None
        state.last_release_s = release
        state.pending = None
        state.onset_row = None

    def _release(self, state, row, batch):
        if row.last_offset + 1 >= row.substep_count:
            return
        if state.latch is not None and state.release_s is None:
            state.release_s = row_release(
                row, self.policy.macro_separation_s)

    def _expire(self, time_s, present):
        for source_id, state in self.states.items():
            if source_id in present:
                continue
            self._expire_state(state, time_s)

    def _expire_state(self, state, time_s):
        if state.release_s is None or time_s < state.release_s:
            return
        state.last_release_s = state.release_s
        state.latch = None
        state.release_s = None
        state.pending = None

    def _absent(self, source_id, batch):
        state = self.states[source_id]
        if state.pending is not None:
            self._push(state, state.pending.row, batch)
            state.pending = None
            return
        if state.latch is None:
            return
        start = batch.time_s - batch.duration_s
        if state.absent_since is None:
            state.absent_since = start
        state.release_s = (state.absent_since
                           + self.policy.macro_separation_s)

    def _write(self, batch, time_s, payload):
        if self.sink is None:
            return
        from .automatic_contact_stream import EventRecord
        record = EventRecord(
            self._sample(batch), time_s, str(self._sample(batch)), payload)
        write = getattr(self.sink, "write_event", self.sink.append)
        write(record)

    def _sample(self, batch):
        return (batch.sample_index if hasattr(batch, "sample_index")
                else batch.capture_sequence)

    def _count_unknown(self, count, name):
        object.__setattr__(
            self.diagnostics, name, getattr(self.diagnostics, name) + count)
        self._note(name, count)

    def _bump(self, name):
        object.__setattr__(self.diagnostics, name,
                           getattr(self.diagnostics, name) + 1)

    def _note(self, name, value):
        self._recent.append((name, value))
        object.__setattr__(self.diagnostics, "recent", tuple(self._recent))

    def _reject(self, name, source_id):
        counts = self.diagnostics.rejection_counts
        counts[name] = counts.get(name, 0) + 1
        self._note(name, source_id)
