"""Bounded contact-membership crossfades for statistical texture sources."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class ContactStateMixer:
    """Retain scalar source membership and weights, never episode audio."""

    sample_rate: int = 48000
    membership: frozenset = field(default_factory=frozenset)
    weights: dict = field(default_factory=dict)
    transition_count: int = 0
    last_transition: dict | None = None

    def plan(self, active, onsets, durations, count, origin_sample=0):
        """Blend incumbent and entering contact states over measured rows."""
        current = frozenset(active)
        start = dict(self.weights)
        target = dict(start)
        onset, duration = self._change(current, active, onsets, durations,
                                       origin_sample)
        if not current:
            target = {}
        elif not self.membership:
            target = _uniform(current)
        elif current != self.membership:
            incumbent = current & self.membership
            entering = current - self.membership
            target = (_state_weights(incumbent, entering) if entering
                      else _uniform(current))
        self.membership = current
        self.weights = target
        return _envelope(start, target, onset, duration, count)

    def _change(self, current, active, onsets, durations, origin_sample):
        entering = current - self.membership
        if not self.membership or not entering:
            return 0, 0
        values = [max(0.0, float(onsets[name])) for name in entering]
        spans = [max(1.0, float(durations[name])) for name in entering]
        onset = min(values)
        duration = max(spans)
        self.transition_count += 1
        self.last_transition = {
            "onset_s": (origin_sample + onset) / self.sample_rate,
            "duration_s": duration / self.sample_rate,
            "entering_sources": sorted(entering),
            "incumbent_sources": sorted(current & self.membership),
        }
        return onset, duration


def _uniform(sources):
    scale = 1.0 / math.sqrt(len(sources))
    return {name: scale for name in sources}


def _state_weights(incumbent, entering):
    values = _uniform(incumbent)
    values.update(_uniform(entering))
    return {name: value / math.sqrt(2.0) for name, value in values.items()}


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
