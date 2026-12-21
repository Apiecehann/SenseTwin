"""Report contact energy credit without limiting synthesized pressure.

Physical synthesis remains linear until final microphone delivery. Credit is
retained as a diagnostic so callers can compare rendered energy with the work
reported by the observation without modifying the source pressure.

Listener credit uses the conservative minimum geometry factor among registered
source anchors. A modal-only path with no anchor keeps the one-metre credit;
discrete-event credit moves to its propagated arrival sample.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.constants import AIR_IMPEDANCE, SR
from .listener import (
    active_listener, listener_distance_scale, listener_event_arrival,
    listener_event_distance_scale,
)

FULL_FIELD_POWER_SCALE = AIR_IMPEDANCE / (4 * math.pi)
FULL_FIELD_CREDIT_SCALE = FULL_FIELD_POWER_SCALE * SR


def pressure_samples(pressure) -> np.ndarray:
    """Preserve pascals above full scale and reject float32 overflow."""
    with np.errstate(over="ignore", invalid="ignore"):
        samples = np.asarray(pressure, dtype=np.float32)
    _require_finite(samples)
    return samples


def source_report(obs, pressure, metadata):
    """Measure the reference sum once before spatial listener processing."""
    samples = pressure_samples(pressure)
    if active_listener.get() is not None:
        return samples, metadata
    return samples, {**metadata, **_budget_metadata(obs, samples)}


class PressureBudgetMixin:
    """Finalize linear pressure and retain contact-credit diagnostics."""

    @staticmethod
    def _contact_credit(obs):
        """Geometry-adjusted source credit for diagnostics only."""
        if getattr(obs, "friction_sources", ()):
            from .friction import friction_credit
            return _event_credit(obs, friction_credit(obs))
        credit = _power_channel(obs)*FULL_FIELD_POWER_SCALE
        if active_listener.get() is not None:
            credit *= listener_distance_scale(obs.n_samples)
        return _event_credit(obs, credit)

    def _finalize_listener_pcm(self, pressure, obs):
        """Report listener energy using the receive geometry."""
        credit = self._contact_credit(obs)
        samples = pressure_samples(pressure)
        return samples, _listener_budget_metadata(obs, samples, credit)

    def _finalize_object_pressure(self, pressure):
        """Read out the source ledger without changing the waveform."""
        return pressure_samples(pressure), {"pressure_budget": {
            "clipped": False}}

    def _finalize_pressure(self, pressure, obs):
        samples = pressure_samples(pressure)
        return samples, _budget_metadata(obs, samples)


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
    power = _power_samples(obs.power_w_48k, obs.n_samples)
    if getattr(obs, "mechanism_kind", "") in {
            "granular_flow", "soft_deform_fracture", "fluid_basin_stir"}:
        power += _power_samples(obs.aux_power_w_48k, obs.n_samples)
    return power


def _power_samples(values, count):
    power = np.asarray(values, dtype=float)
    if not power.size:
        return np.zeros(count)
    if power.shape != (count,):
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
    """Input joules and one-metre reference energy from pressure."""
    return {
        "pressure_budget": {
            "credited_work_j": _credited_work(obs),
            "source_reference_energy_j": radiated_energy(pcm),
            "clipped": False,
        },
    }


def _listener_budget_metadata(obs, pcm, credit) -> dict:
    """Listener-channel energy and geometry-corrected event/power credit."""
    return {
        "pressure_budget": {
            "listener_energy_j": radiated_energy(pcm),
            "listener_credit_work_j": float(np.sum(credit))
            / FULL_FIELD_CREDIT_SCALE,
            "clipped": False,
        },
    }


def radiated_energy(pcm) -> float:
    """Full-space joules represented by the pressure samples."""
    pressure = pcm.astype(float)
    return float(
        4.0 * np.pi * np.sum(pressure ** 2) / (AIR_IMPEDANCE * SR))


def _require_finite(pcm) -> None:
    if not np.all(np.isfinite(pcm)):
        raise ValueError("Rendered pressure must be finite")
