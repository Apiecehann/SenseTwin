"""Bounded contact-membership crossfades for statistical texture sources."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
from scipy.signal import lfilter


@dataclass
class ContactStateMixer:
    """Retain scalar source membership and weights, never episode audio."""

    sample_rate: int = 48000
    membership: frozenset = field(default_factory=frozenset)
    weights: dict = field(default_factory=dict)
    transition_count: int = 0
    last_transition: dict | None = None
    cohort: frozenset = field(default_factory=frozenset)
    cohort_until: int = 0
    power_sum: dict = field(default_factory=dict)
    power_count: dict = field(default_factory=dict)
    radiated_sum: dict = field(default_factory=dict)
    total_radiated: float = 0.0
    total_allowance: float = 0.0
    highpass_state: dict = field(default_factory=dict)
    last_span: dict = field(default_factory=dict)
    scale_tail: float = 1.0
    scale_peak: float = 1.0
    last_sample: np.ndarray | None = None

    def join_window(self, values, fade_samples):
        """Remove window-boundary offsets over a measured contact span."""
        if self.last_sample is not None and len(values):
            count = min(len(values), max(1, int(fade_samples)))
            decay = np.linspace(1.0, 0.0, count)
            values[:count] -= (values[0] - self.last_sample) * decay[:, None]
        if len(values):
            self.last_sample = values[-1].copy()

    def highpass(self, name, values, cutoff_hz):
        """Remove sub-contact-timescale drift with bounded causal state."""
        alpha = math.exp(-2.0 * math.pi * cutoff_hz / self.sample_rate)
        state = self.highpass_state.get(name, np.zeros((1, values.shape[1])))
        clean, state = lfilter((1.0, -1.0), (1.0, -alpha), values,
                               axis=0, zi=state)
        self.highpass_state[name] = state
        return clean

    def observe(self, name, values):
        """Normalize texture with a bounded running mean-square estimate."""
        centered = values - np.mean(values, axis=0, keepdims=True)
        power = float(np.mean(centered ** 2))
        if power <= 0.0:
            return self.normalization(name)
        count = values.shape[0]
        total = self.power_sum.get(name, 0.0) + power * count
        samples = self.power_count.get(name, 0) + count
        self.power_sum[name] = total
        self.power_count[name] = samples
        return self.normalization(name)

    def normalization(self, name):
        count = self.power_count.get(name, 0)
        if count <= 0:
            return 1.0
        return max(1.e-15, float(np.sqrt(self.power_sum[name] / count)))

    def plan(self, active, onsets, durations, count, origin_sample=0,
             power=None):
        """Blend incumbent and entering contact states over measured rows."""
        current = frozenset(name for name, on in active.items() if on)
        for name in current:
            self.last_span[name] = max(1.0, float(durations.get(name, 1.0)))
        start = dict(self.weights)
        onset, duration, entering = self._change(
            current, onsets, durations, origin_sample)
        target = self._target(current != self.membership, current, entering,
                              power)
        self.membership = current
        self.weights = target
        return _envelope(start, target, onset, duration, count)

    def _target(self, changed, current, entering, power):
        if not current:
            return {}
        if self.membership and not changed:
            return dict(self.weights)
        return self._changed_target(current, entering, power)

    def _changed_target(self, current, entering, power):
        if not self.membership or not entering:
            return _group_weights(current, power)
        incumbent = current - entering
        return _state_weights(incumbent, entering, power)

    def _change(self, current, onsets, durations, origin_sample):
        arriving = current - self.membership
        departing = self.membership - current
        if not self.membership:
            return 0, 0, frozenset()
        if not arriving:
            return self._departure(departing)
        return self._arrival(current, arriving, onsets, durations,
                             origin_sample)

    def _departure(self, departing):
        duration = max((self.last_span.get(name, 1.0)
                        for name in departing), default=0.0)
        self.cohort = frozenset()
        self.cohort_until = 0
        return 0, duration, frozenset()

    def _arrival(self, current, arriving, onsets, durations, origin_sample):
        values = [max(0.0, float(onsets[name])) for name in arriving]
        spans = [max(1.0, float(durations[name])) for name in arriving]
        onset = min(values)
        duration = max(spans)
        absolute = int(round(origin_sample + onset))
        if absolute <= self.cohort_until:
            entering = (self.cohort | arriving) & current
        else:
            entering = arriving
        self.cohort = frozenset(entering)
        self.cohort_until = max(self.cohort_until,
                                int(round(absolute + duration)))
        self.transition_count += 1
        self.last_transition = {
            "onset_s": (origin_sample + onset) / self.sample_rate,
            "duration_s": duration / self.sample_rate,
            "entering_sources": sorted(entering),
            "incumbent_sources": sorted(current - entering),
        }
        return onset, duration, entering


def _uniform(sources):
    scale = 1.0 / math.sqrt(len(sources))
    return {name: scale for name in sources}


def _state_weights(incumbent, entering, power):
    values = _group_weights(incumbent, power)
    values.update(_group_weights(entering, power))
    old_share = 1.0 / (1.0 + len(entering))
    new_share = 1.0 - old_share
    return {name: value * (old_share if name in incumbent else new_share)
            for name, value in values.items()}


def _group_weights(sources, power):
    if not sources:
        return {}
    if not power:
        return {name: 1.0 / len(sources) for name in sources}
    return _normalized_power_weights(sources, power)


def _normalized_power_weights(sources, power):
    values = {name: max(0.0, float(power.get(name, 0.0))) ** 0.1
               for name in sources}
    total = sum(values.values())
    if total <= 0.0:
        return _uniform(sources)
    return {name: value / total for name, value in values.items()}


def _envelope(start, target, onset, duration, count):
    first = min(count, max(0, int(round(onset))))
    last = min(count, max(first + 1, int(round(onset + duration))))
    blend = _blend(last - first)
    result = {}
    for name in set(start) | set(target):
        values = np.full(count, float(target.get(name, 0.0)))
        values[:first] = float(start.get(name, 0.0))
        values[first:last] = (
            float(start.get(name, 0.0)) * (1.0 - blend)
            + float(target.get(name, 0.0)) * blend)
        result[name] = values
    return result


def _blend(count):
    if count <= 1:
        return np.ones(max(0, count))
    return 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, count))
