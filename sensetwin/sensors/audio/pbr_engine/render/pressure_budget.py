"""Cap radiated pressure at the work the observation credits.

A rendered pressure may not carry more acoustic energy than the contact
credited it, so it is limited to the work available at each sample. This is
what keeps a voice passive: the same contact can sound quieter than the work
allows, but never louder.

Listener credit uses the conservative minimum geometry factor among registered
source anchors. A modal-only path with no anchor keeps the one-metre credit;
discrete-event credit moves to its propagated arrival sample.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.constants import AIR_IMPEDANCE, SR
from .constants import GLOBAL_MIC_GAIN
from .listener import (
    active_listener, listener_distance_scale, listener_event_arrival,
    listener_event_distance_scale,
)

FULL_FIELD_POWER_SCALE = AIR_IMPEDANCE / (4 * math.pi)
FULL_FIELD_CREDIT_SCALE = FULL_FIELD_POWER_SCALE * SR


def pcm_samples(pressure, *, apply_gain: bool = True,
                clip: bool = True) -> np.ndarray:
    """Shared gain and float32 conversion before the sole output clip."""
    values = np.asarray(pressure, dtype=float)
    if apply_gain:
        values = GLOBAL_MIC_GAIN * values
    _require_finite(values)
    pcm = values.astype(np.float32)
    _require_finite(pcm)
    return np.clip(pcm, -1.0, 1.0) if clip else pcm


class PressureBudgetMixin:
    """Limit rendered pressure to the contact work credited at each sample."""

    @staticmethod
    def _budget_pressure(pressure, credit):
        """Limit cumulative squared pressure to credited work per sample."""
        pressure, credit = _budget_arrays(pressure, credit)
        if active_listener.get() is not None:
            return PressureBudgetMixin._budget_pressure_scaled(
                pressure, credit)
        return _budget_pressure_legacy(pressure, credit)

    @staticmethod
    def _budget_pressure_scaled(pressure, credit):
        """Homogeneous fallback that avoids overflow for extreme amplitudes."""
        scale = max(float(np.max(np.abs(pressure), initial=0.0)),
                    float(np.sqrt(np.max(credit, initial=0.0))), 1.0)
        active = np.flatnonzero((pressure != 0.0) | (credit != 0.0))
        limited = np.zeros_like(pressure)
        if not len(active):
            return limited
        start, stop = int(active[0]), int(active[-1]) + 1
        values = pressure[start:stop] / scale
        allowance = credit[start:stop] / scale / scale
        limited[start:stop] = _limit_budget(values, allowance)
        return limited * scale

    @staticmethod
    def _contact_credit(obs):
        """The pressure squared this microphone channel may carry."""
        if getattr(obs, "friction_sources", ()):
            from .friction import friction_credit
            return _event_credit(obs, friction_credit(obs))
        credit = _power_channel(obs)*FULL_FIELD_POWER_SCALE
        if active_listener.get() is not None:
            credit *= listener_distance_scale(obs.n_samples)
        return _event_credit(obs, credit)

    def _finalize_listener_pcm(self, pcm, obs):
        """Budget a rendered channel using its own energy and geometry."""
        pressure = np.asarray(pcm, dtype=float) / GLOBAL_MIC_GAIN
        credit = self._contact_credit(obs)
        limited = self._budget_pressure(pressure, credit)
        finalized = (GLOBAL_MIC_GAIN * limited).astype(np.float32)
        _require_finite(finalized)
        clipped = bool(np.any(np.abs(finalized) >= 1.0))
        finalized = np.clip(finalized, -1.0, 1.0)
        budget = _listener_budget_metadata(obs, finalized, credit)
        budget["pressure_budget"]["clipped"] = clipped
        return finalized, budget

    def _finalize_object_pressure(self, pressure, *, apply_gain: bool = True):
        """Finalize object pressure with gain unless already at raw level."""
        pcm = pcm_samples(pressure, apply_gain=apply_gain)
        clipped = bool(np.any(np.abs(pcm) >= 1.0))
        return pcm, {"pressure_budget": {"clipped": clipped}}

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


def _budget_arrays(pressure, credit):
    pressure = np.asarray(pressure, dtype=float)
    credit = np.asarray(credit, dtype=float)
    finite = np.all(np.isfinite(pressure)) and np.all(np.isfinite(credit))
    if not finite:
        raise ValueError("Pressure and credit must be finite")
    return pressure, credit


def _budget_pressure_legacy(pressure, credit):
    """Retain the original vectorized limiter's floating-point order.

    For nonnegative credit this is the exact-arithmetic equivalent of the
    sequential limiter: cumulative spend is cumulative cost minus the running
    maximum positive deficit. Subtracting nearly equal cumulative values can
    lose tiny credit, so the listener path uses _limit_budget's stable form.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        cost = pressure**2
    if not np.all(np.isfinite(cost)):
        return PressureBudgetMixin._budget_pressure_scaled(pressure, credit)
    deficit = np.cumsum(cost - credit)
    excess = np.diff(
        np.maximum.accumulate(np.maximum(deficit, 0.)), prepend=0.)
    return np.where(
        excess > 0, np.copysign(
            np.sqrt(np.maximum(0., cost-excess)), pressure), pressure)


def _event_credit(obs, credit):
    if active_listener.get() is None:
        return _legacy_event_credit(obs, credit)
    return _listener_event_credit(obs, credit)


def _legacy_event_credit(obs, credit):
    for event in obs.events:
        at = round(event.time_s*SR)
        if 0 <= at < len(credit):
            credit[at] += event.energy_j*FULL_FIELD_CREDIT_SCALE
    return credit


def _add_listener_event_credit(event, credit, n):
    at = round(event.time_s*SR)
    if not 0 <= at < len(credit):
        return
    position = getattr(event, "position_m", None)
    arrival = listener_event_arrival(event.time_s, position, n)
    if arrival is None:
        return
    scale = listener_event_distance_scale(event.time_s, position, n)
    credit[arrival] += event.energy_j*FULL_FIELD_CREDIT_SCALE*scale


def _listener_event_credit(obs, credit):
    for event in obs.events:
        _add_listener_event_credit(event, credit, obs.n_samples)
    return credit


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
    events = _event_work(obs)
    if getattr(obs, "friction_sources", ()):
        from .friction import friction_credited_work
        return friction_credited_work(obs) + events
    power = float(np.sum(_power_channel(obs))) / SR
    return float(power + events)


def _event_work(obs) -> float:
    return float(sum(
        event.energy_j for event in obs.events
        if 0 <= round(event.time_s*SR) < obs.n_samples
    ))


def _budget_metadata(obs, pcm) -> dict:
    """Input joules and one-metre reference energy from final PCM."""
    return {
        "pressure_budget": {
            "credited_work_j": _credited_work(obs),
            "source_reference_energy_j": _radiated_energy(pcm),
            "clipped": bool(np.any(np.abs(pcm) >= 1.0)),
        },
    }


def _listener_budget_metadata(obs, pcm, credit) -> dict:
    """Listener-channel energy and geometry-corrected event/power credit."""
    return {
        "pressure_budget": {
            "listener_energy_j": _radiated_energy(pcm),
            "listener_credit_work_j": float(np.sum(credit))
            / FULL_FIELD_CREDIT_SCALE,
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


def _limit_budget(values, allowance):
    """Vectorized prefix limiting without subtracting large near-equals.

    A sample is limited only when its deficit exceeds all earlier deficits.
    At that record, spend equals cumulative credit; between records, spend is
    that credited base plus intervening cost. This is the legacy prefix-max
    rule, but room is formed from credited bases rather than cost - deficit.
    """
    if not len(values):
        return values.copy()
    cost = values**2
    cost_prefix = np.concatenate(([0.], np.cumsum(cost)))
    credit_prefix = np.concatenate(([0.], np.cumsum(allowance)))
    deficit = cost_prefix[1:] - credit_prefix[1:]
    peak = np.maximum.accumulate(np.maximum(deficit, 0.))
    prior_peak = np.concatenate(([0.], peak[:-1]))
    record = deficit > prior_peak
    positions = np.where(record, np.arange(1, len(values) + 1), 0)
    latest = np.maximum.accumulate(positions)
    previous = np.concatenate(([0], latest[:-1]))
    spent_before = credit_prefix[previous] + (
        cost_prefix[:-1] - cost_prefix[previous])
    room = credit_prefix[1:] - spent_before
    magnitude = np.sqrt(np.maximum(0., np.minimum(cost, room)))
    return np.where(record, np.copysign(magnitude, values), values)
