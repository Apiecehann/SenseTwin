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


class PressureBudgetMixin:
    """Limit rendered pressure to the contact work credited at each sample."""

    @staticmethod
    def _budget_pressure(pressure, credit):
        """Limit cumulative squared pressure to the work credited up to each sample."""
        cost = pressure**2
        deficit = np.cumsum(cost - credit)
        excess = np.diff(np.maximum.accumulate(np.maximum(deficit, 0.)), prepend=0.)
        return np.where(excess > 0, np.copysign(np.sqrt(np.maximum(0., cost-excess)), pressure), pressure)

    @staticmethod
    def _contact_credit(obs):
        """The watts each sample may radiate, from continuous power and the energy of each event."""
        watts = _power_channel(obs)
        for event in obs.events:
            at = round(event.time_s*SR)
            if 0 <= at < len(watts):
                watts[at] += SR*event.energy_j
        return watts*(AIR_IMPEDANCE/(2*math.pi))


def _power_channel(obs):
    """A sample-aligned non-negative power channel, zero when unstated."""
    power = np.asarray(obs.power_w_48k, dtype=float)
    if not power.size:
        return np.zeros(obs.n_samples)
    if power.shape != (obs.n_samples,):
        raise ValueError("power_w_48k must be sample-aligned")
    return np.maximum(power, 0.).copy()
