"""Bilateral continuous friction rendering through assembled group banks.

The source tangential force acts on member B; member A receives its reaction.
Local direct texture is opt-in; the default renders structural banks only.
"""
from __future__ import annotations

import numpy as np

from ..core.constants import SR
from ..core.friction_tracks import resample_friction_source_active
from .friction_batch import render_prepared
from .friction_geometry import contact_position
# Compatibility re-exports for existing private friction diagnostics.
from .friction_gains import (
    expanded_bank as _expanded_bank,
    fixed_gains as _fixed_gains,
    fixed_listener_source as _fixed_listener_source,
    full_gains as _full_gains,
    static_listener as _static_listener,
    window_gains as _window_gains,
)
from .friction_prepared import (
    FrictionRenderError, PreparedFrictionRender, prepare_friction_source,
)
from .listener import active_listener
from .listener_geometry import _MIN_DISTANCE_M, retarded_span
from .listener_geometry import retarded_geometry as _retarded_geometry
from .pressure_budget import FULL_FIELD_POWER_SCALE
from .rigid.pulse import _bank_readout_gains
from .windows import propagation_margin
from .windows import render_span


class FrictionMixin:
    """Mechanism entry point for observations carrying friction sources."""

    def _render_friction_impact(self, obs, *, direct: bool | None = None):
        prepared = prepare_friction_source(self, obs, direct=direct)
        return prepared.render(self, obs)


def render_prepared_raw(renderer, prepared: PreparedFrictionRender,
                        direct: bool, *, workers: int = 2
                        ) -> tuple[np.ndarray, dict]:
    """Render source/bank-ordered local windows in one native batch.

    ``workers`` remains accepted for API compatibility; Python gains are
    materialized serially and native dispatch alone owns parallelism.
    """
    if direct:
        raise FrictionRenderError("Direct friction is not energy-audited")
    audio = np.zeros(prepared.n_samples, dtype=np.float64)
    render_prepared(renderer, prepared, audio)
    return audio, dict(prepared.meta)


def _render_bank(renderer, bank, drive: np.ndarray, span=None, n=None,
                 drive_start: int = 0) -> np.ndarray:
    """Compatibility wrapper returning one full-clip diagnostic channel."""
    n = drive.shape[1] + drive_start if n is None else n
    audio = np.zeros(n, dtype=np.float64)
    _render_bank_into(renderer, bank, drive, audio, drive_start, n, span)
    return audio


def _render_bank_into(renderer, bank, drive: np.ndarray, audio: np.ndarray,
                      drive_start: int = 0, n_samples: int | None = None,
                      span=None) -> None:
    """Add one active+decay window directly into the final channel."""
    n_samples = len(audio) if n_samples is None else n_samples
    window = _bank_window(bank, drive, drive_start, n_samples, span)
    if window is None:
        return
    from .friction_batch import render_bank

    render_bank(renderer, bank, drive, audio, drive_start, n_samples, span)


def _bank_window(bank, drive, drive_start, n_samples, span=None):
    margin = _bank_propagation_margin(bank, n_samples)
    start, stop = render_span(bank, drive, drive_start, n_samples)
    start, stop = _clip_render_span(start, stop, span, n_samples)
    if stop <= start:
        return None
    return start, stop, margin


def _bank_propagation_margin(bank, n_samples):
    listener = active_listener.get()
    if listener is None:
        return 0
    if _fixed_listener_source(bank):
        return 0
    return propagation_margin(listener, bank, n_samples)


def _clip_render_span(start, stop, span, n_samples):
    if span is None:
        return start, stop
    start = max(start, min(int(span[0]), n_samples))
    stop = min(stop, max(int(span[1]), start))
    return start, stop


def _local_drive(drive, offset, start, stop):
    first = max(0, start - offset)
    last = min(drive.shape[1], stop - offset)
    values = np.zeros((drive.shape[0], stop - start), dtype=np.float64)
    if last > first:
        first_out = first - (start - offset)
        values[:, first_out:first_out + last - first] = drive[:, first:last]
    return values


def _readout_gains(bank, n: int, span=None, offset: int = 0):
    if active_listener.get() is None:
        return _bank_readout_gains(bank, n)
    if span is None or span[1] - span[0] == n:
        return _full_gains(bank, n, offset)
    return _window_gains(bank, n, span, offset)


def _source_credit(source, position, n: int) -> np.ndarray:
    power = np.asarray(source.power_w, dtype=np.float64)
    credit = power * FULL_FIELD_POWER_SCALE
    listener = active_listener.get()
    if listener is None:
        return credit
    active = np.flatnonzero(power > 0.0)
    if not len(active):
        return credit
    span = int(active[0]), int(active[-1]) + 1
    geometry = _geometry_position(source, position, n)
    distance, _ = _retarded_geometry(geometry, listener, n, span)
    start, stop = span
    credit[start:stop] /= np.maximum(
        distance, _MIN_DISTANCE_M) ** 2
    return credit


def _geometry_position(source, position, n: int) -> np.ndarray:
    active = np.flatnonzero(np.asarray(source.power_w) > 0.0)
    if not len(active):
        return np.broadcast_to(position[:1], (n, 3))
    indices = np.searchsorted(active, np.arange(n))
    nearest = np.clip(indices, 0, len(active) - 1)
    return position[active[nearest]]


def friction_credit(obs) -> np.ndarray:
    """Sum independent per-source credit without a global minimum anchor."""
    credit = np.zeros(obs.n_samples, dtype=np.float64)
    for source in obs.friction_sources:
        sparse = _sparse_credit(source, obs.n_samples)
        if sparse is not None:
            start, power, position = sparse
            credit += _credit_values(start, power, position, obs.n_samples)
    return credit


def _sparse_credit(source, n: int):
    sampled, start = resample_friction_source_active(source, n)
    if not np.any(sampled.power_w > 0.0):
        return None
    return start, sampled.power_w, contact_position(sampled)


def _credit_values(start, power, position, n: int):
    credit = np.zeros(n, dtype=np.float64)
    stop = start + len(power)
    values = power * FULL_FIELD_POWER_SCALE
    listener = active_listener.get()
    if listener is not None:
        distance, _ = retarded_span(position, listener, n, (start, stop))
        values /= np.maximum(distance, _MIN_DISTANCE_M) ** 2
    credit[start:stop] = values
    return credit


def friction_credited_work(obs) -> float:
    """Continuous source work in joules, counted once per source."""
    total = 0.0
    for source in obs.friction_sources:
        sparse = _sparse_credit(source, obs.n_samples)
        if sparse is not None:
            total += float(np.sum(sparse[1])) / SR
    return total
