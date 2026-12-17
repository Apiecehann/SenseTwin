"""Pure causal contact-pair impact detection and tangential activity."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Literal

HIT_CLOSING_M_S = 0.05
REARM_CLOSING_M_S = 0.02
REARM_QUIET_S = 0.08
APPROACH_QUIET_S = 0.25
CONTACT_FORCE_N = 0.25
SLIP_ACTIVITY_M_S = 0.025


@dataclass(frozen=True)
class ContactPairSample:
    """One canonical pair observation at a control-step boundary."""

    time_s: float
    pair_id: str
    force_n: float
    closing_speed_m_s: float
    slip_speed_m_s: float
    occupied: bool
    valid: bool = True


@dataclass(frozen=True)
class ContactImpact:
    """One authoritative impact emitted by a pair state transition."""

    time_s: float
    energy_j: float
    pair_id: str
    closing_speed_m_s: float
    slip_speed_m_s: float
    kind: str = "contact_impact"
    source: str = "contact"


@dataclass(frozen=True)
class ContactImpactThresholds:
    """Configurable thresholds with the Bench contract defaults."""

    hit_closing_m_s: float = HIT_CLOSING_M_S
    rearm_closing_m_s: float = REARM_CLOSING_M_S
    rearm_quiet_s: float = REARM_QUIET_S
    approach_quiet_s: float = APPROACH_QUIET_S
    contact_force_n: float = CONTACT_FORCE_N
    slip_activity_m_s: float = SLIP_ACTIVITY_M_S


_Phase = Literal["ARMED", "APPROACH", "LATCHED"]


@dataclass
class _PairState:
    phase: _Phase = "ARMED"
    candidate_peak: float = 0.0
    quiet_since: float | None = None


class ContactImpactDetector:
    """Detect impacts independently per canonical pair without I/O."""

    def __init__(
        self,
        thresholds: (
            ContactImpactThresholds | Mapping[str, float] | None
        ) = None,
    ) -> None:
        if thresholds is None:
            thresholds = ContactImpactThresholds()
        elif isinstance(thresholds, Mapping):
            thresholds = ContactImpactThresholds(**thresholds)
        self.thresholds = thresholds
        self.reset()

    def reset(self) -> None:
        """Discard all episode-local pair state and force baselines."""
        self._states: dict[str, _PairState] = {}
        self._previous_forces: dict[str, float] = {}
        self._last_times: dict[str, float] = {}

    def observe(self, sample: ContactPairSample) -> ContactImpact | None:
        """Consume one valid sample and return at most one causal impact."""
        if not self._accepts(sample):
            return None
        state = self._states.get(sample.pair_id)
        if state is None:
            return self._seed(sample)
        return self._continue(state, sample)

    def activity(self, sample: ContactPairSample) -> float:
        """Return current pair-relative slip activity without using history."""
        if not _valid_sample(sample):
            return 0.0
        return self._contact_activity(sample)

    def _accepts(self, sample: ContactPairSample) -> bool:
        return _valid_sample(sample) and self._ordered(sample)

    def _contact_activity(self, sample: ContactPairSample) -> float:
        if not _positive_contact(sample, self.thresholds):
            return 0.0
        slip = sample.slip_speed_m_s
        if slip <= self.thresholds.slip_activity_m_s:
            return 0.0
        return min(1.0, slip / 0.15)

    def _ordered(self, sample: ContactPairSample) -> bool:
        last = self._last_times.get(sample.pair_id)
        return last is None or sample.time_s >= last

    def _seed(self, sample: ContactPairSample) -> ContactImpact | None:
        state = _PairState()
        if sample.occupied and not _first_impact_candidate(
            sample, self.thresholds
        ):
            self._latch(state, sample)
        self._states[sample.pair_id] = state
        self._previous_forces[sample.pair_id] = 0.0
        self._last_times[sample.pair_id] = sample.time_s
        if state.phase == "LATCHED":
            return None
        return self._continue(state, sample)

    def _continue(
        self, state: _PairState, sample: ContactPairSample
    ) -> ContactImpact | None:
        previous_force = self._previous_forces[sample.pair_id]
        self._previous_forces[sample.pair_id] = sample.force_n
        self._last_times[sample.pair_id] = sample.time_s
        peak = self._advance(state, sample)
        if peak is None:
            return None
        return self._emit_or_none(sample, previous_force, peak)

    def _advance(
        self, state: _PairState, sample: ContactPairSample
    ) -> float | None:
        if state.phase == "LATCHED":
            self._update_rearm(state, sample)
            return None
        peak = self._candidate_peak(state, sample)
        return self._armed_or_approach(state, sample, peak)

    def _armed_or_approach(
        self, state: _PairState, sample: ContactPairSample, peak: float
    ) -> float | None:
        if state.phase == "APPROACH":
            return self._await_contact(state, sample, peak)
        if sample.occupied:
            self._latch(state, sample)
        return None

    def _await_contact(
        self, state: _PairState, sample: ContactPairSample, peak: float
    ) -> float | None:
        if not sample.occupied:
            self._update_rearm(state, sample)
            return None
        return self._contact_transition(state, sample, peak)

    def _contact_transition(
        self, state: _PairState, sample: ContactPairSample, peak: float
    ) -> float | None:
        self._latch(state, sample)
        return peak if sample.occupied else None

    def _latch(
        self, state: _PairState, sample: ContactPairSample
    ) -> None:
        state.phase = "LATCHED"
        quiet = sample.closing_speed_m_s <= self.thresholds.rearm_closing_m_s
        state.quiet_since = sample.time_s if quiet else None

    def _candidate_peak(
        self, state: _PairState, sample: ContactPairSample
    ) -> float:
        if sample.closing_speed_m_s >= self.thresholds.hit_closing_m_s:
            state.candidate_peak = max(
                state.candidate_peak, sample.closing_speed_m_s
            )
            if state.phase == "ARMED":
                state.phase = "APPROACH"
        return state.candidate_peak

    def _update_rearm(
        self, state: _PairState, sample: ContactPairSample
    ) -> None:
        quiet = self.thresholds.rearm_closing_m_s
        if sample.closing_speed_m_s > quiet:
            state.quiet_since = None
            return
        self._accumulate_quiet(state, sample)

    def _accumulate_quiet(
        self, state: _PairState, sample: ContactPairSample
    ) -> None:
        if state.quiet_since is None:
            state.quiet_since = sample.time_s
            return
        elapsed = sample.time_s - state.quiet_since
        quiet_limit = _quiet_limit(state, self.thresholds)
        if elapsed < quiet_limit:
            return
        state.phase = "ARMED"
        state.candidate_peak = 0.0
        state.quiet_since = None

    def _emit_or_none(
        self,
        sample: ContactPairSample,
        previous_force: float,
        peak: float,
    ) -> ContactImpact | None:
        if peak < self.thresholds.hit_closing_m_s:
            return None
        force_delta = max(0.0, sample.force_n - previous_force)
        energy = min(
            0.08,
            max(0.002, 0.0018 * force_delta * (0.15 + peak)),
        )
        return ContactImpact(
            time_s=sample.time_s,
            energy_j=energy,
            pair_id=sample.pair_id,
            closing_speed_m_s=peak,
            slip_speed_m_s=sample.slip_speed_m_s,
        )


def _valid_sample(sample: ContactPairSample) -> bool:
    if not isinstance(sample, ContactPairSample):
        return False
    return _enabled_sample(sample)


def _quiet_limit(
    state: _PairState, thresholds: ContactImpactThresholds
) -> float:
    if state.phase == "APPROACH":
        return thresholds.approach_quiet_s
    return thresholds.rearm_quiet_s


def _enabled_sample(sample: ContactPairSample) -> bool:
    if not sample.valid:
        return False
    return _valid_identity(sample) and _valid_measurements(sample)


def _valid_identity(sample: ContactPairSample) -> bool:
    if not isinstance(sample.pair_id, str):
        return False
    if not isinstance(sample.occupied, bool):
        return False
    return bool(sample.pair_id.strip()) and sample.time_s >= 0.0


def _valid_measurements(sample: ContactPairSample) -> bool:
    values = (
        sample.time_s,
        sample.force_n,
        sample.closing_speed_m_s,
        sample.slip_speed_m_s,
    )
    if not all(_finite(value) for value in values):
        return False
    if sample.force_n < 0.0 or sample.slip_speed_m_s < 0.0:
        return False
    return True


def _finite(value: float) -> bool:
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    return math.isfinite(value)


def _positive_contact(
    sample: ContactPairSample, thresholds: ContactImpactThresholds
) -> bool:
    return sample.occupied and sample.force_n >= thresholds.contact_force_n


def _first_impact_candidate(
    sample: ContactPairSample, thresholds: ContactImpactThresholds
) -> bool:
    return (
        sample.occupied
        and sample.closing_speed_m_s >= thresholds.hit_closing_m_s
    )
