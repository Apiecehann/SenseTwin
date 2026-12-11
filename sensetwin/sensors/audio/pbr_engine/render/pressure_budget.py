"""Cap radiated pressure at the work the observation credits.

A rendered pressure may not carry more acoustic energy than the contact
credited it, so it is limited to the work available at each sample. This is
what keeps a voice passive: the same contact can sound quieter than the work
allows, but never louder.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.constants import AIR_IMPEDANCE, SR
from .constants import GLOBAL_MIC_GAIN

FULL_FIELD_POWER_SCALE = AIR_IMPEDANCE / (4 * math.pi)
FULL_FIELD_CREDIT_SCALE = FULL_FIELD_POWER_SCALE * SR


class PressureBudgetMixin:
    """Limit rendered pressure to the contact work credited at each sample."""

    @staticmethod
    def _budget_pressure(pressure, credit):
        """Limit cumulative squared pressure to credited work per sample."""
        cost = pressure**2
        deficit = np.cumsum(cost - credit)
        excess = np.diff(
            np.maximum.accumulate(np.maximum(deficit, 0.)), prepend=0.)
        limited = np.where(
            excess > 0, np.copysign(
                np.sqrt(np.maximum(0., cost-excess)), pressure), pressure)
        return limited

    @staticmethod
    def _contact_credit(obs):
        """The full-field pressure squared each sample may radiate."""
        credit = _power_channel(obs)*FULL_FIELD_POWER_SCALE
        for event in obs.events:
            at = round(event.time_s*SR)
            if 0 <= at < len(credit):
                credit[at] += event.energy_j*FULL_FIELD_CREDIT_SCALE
        return credit

    def _finalize_pressure(self, pressure, obs):
        """Apply the shared public budget, gain and PCM finalization."""
        credit = self._contact_credit(obs)
        limited = self._budget_pressure(pressure, credit)
        pcm = (GLOBAL_MIC_GAIN*limited).astype(np.float32)
        _require_finite(pcm)
        clipped = bool(np.any(np.abs(pcm) >= 1.0))
        pcm = np.clip(pcm, -1.0, 1.0)
        budget = _budget_metadata(obs, pcm)
        budget["pressure_budget"]["clipped"] = clipped
        return pcm, budget


def _power_channel(obs):
    """A sample-aligned non-negative power channel, zero when unstated."""
    power = np.asarray(obs.power_w_48k, dtype=float)
    if not power.size:
        return np.zeros(obs.n_samples)
    if power.shape != (obs.n_samples,):
        raise ValueError("power_w_48k must be sample-aligned")
    return np.maximum(power, 0.).copy()


def _credited_work(obs) -> float:
    """Continuous and discrete input work in joules, without PCM factors."""
    power = float(np.sum(_power_channel(obs))) / SR
    events = sum(
        event.energy_j for event in obs.events
        if 0 <= round(event.time_s*SR) < obs.n_samples
    )
    return float(power + events)


def _budget_metadata(obs, pcm) -> dict:
    """Input joules and energy recovered independently from final PCM."""
    return {
        "pressure_budget": {
            "credited_work_j": _credited_work(obs),
            "radiated_energy_j": _radiated_energy(pcm),
            "clipped": bool(np.any(np.abs(pcm) >= 1.0)),
        },
    }


def _radiated_energy(pcm) -> float:
    """Full-space joules represented by the final normalized PCM samples."""
    pressure = pcm.astype(float) / GLOBAL_MIC_GAIN
    return float(
        4.0 * np.pi * np.sum(pressure ** 2) / (AIR_IMPEDANCE * SR))


def _require_finite(pcm) -> None:
    if not np.all(np.isfinite(pcm)):
        raise ValueError("Rendered pressure must be finite")
