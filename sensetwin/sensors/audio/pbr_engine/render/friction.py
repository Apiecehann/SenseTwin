"""Bilateral continuous friction rendering through assembled group banks.

The source tangential force acts on member B; member A receives its reaction.
Local direct texture is opt-in; the default renders structural banks only.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.constants import SR
from ..core.friction_tracks import resample_friction_source_active
from .friction_geometry import contact_position
from .friction_parallel import render_gain_jobs
from .friction_prepared import (
    FrictionRenderError, PreparedFrictionRender, prepare_friction_source,
)
from .listener import active_listener, listener_gain, listener_gain_track
from .listener_geometry import _MIN_DISTANCE_M, retarded_span
from .listener_geometry import retarded_geometry as _retarded_geometry
from .pressure_budget import FULL_FIELD_POWER_SCALE
from .rigid.pulse import (
    _bank_readout_gains,
    _gain_pointer,
    _native_modes,
    _native_quad,
)
from .windows import bank_window, constant_source, geometry_span
from .windows import listener_window, propagation_margin, render_span

_NATIVE_FORCING = "sdt_pbr_render_principled_bank_from_forcing"


class FrictionMixin:
    """Mechanism entry point for observations carrying friction sources."""

    def _render_friction_impact(self, obs, *, direct: bool | None = None):
        prepared = prepare_friction_source(self, obs, direct=direct)
        return prepared.render(self, obs)


def render_prepared_raw(renderer, prepared: PreparedFrictionRender,
                        direct: bool, *, workers: int = 2
                        ) -> tuple[np.ndarray, dict]:
    """Coherently render local source windows into one final channel.

    ``workers`` bounds independent listener-gain tasks from 1 through 4;
    native accumulation always runs serially in source/bank order.
    """
    if direct:
        raise FrictionRenderError("Direct friction is not energy-audited")
    if active_listener.get() is None:
        workers = 1
    audio = np.zeros(prepared.n_samples, dtype=np.float64)
    render_gain_jobs(renderer, prepared, audio, workers,
                     _bank_window, _local_gains, _render_local)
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
    start, stop, margin = window
    _render_local(renderer, bank, drive, audio, drive_start, start, stop,
                  margin)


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


def _forcing_export(renderer):
    export = getattr(renderer.sdt_so, _NATIVE_FORCING, None)
    if export is None:
        raise FrictionRenderError(
            f"Friction rendering requires native export {_NATIVE_FORCING}"
        )
    return export


def _render_local(renderer, bank, drive, audio, drive_start, start, stop,
                  margin, gains=None):
    export = _forcing_export(renderer)
    count = stop - start
    modes = _native_modes(bank)
    real, imag, stride = (
        _local_gains(bank, start, stop, drive_start, margin)
        if gains is None else gains)
    values = _local_drive(drive, drive_start, start, stop)
    code = export(
        modes, len(modes), _gain_pointer(_native_quad(bank)), None, None,
        _gain_pointer(real), _gain_pointer(imag), stride, values, SR,
        audio[start:stop], count,
    )
    if code:
        raise FrictionRenderError(
            f"Principled continuous bank returned {code}")


def _local_drive(drive, offset, start, stop):
    first = max(0, start - offset)
    last = min(drive.shape[1], stop - offset)
    values = np.zeros((drive.shape[0], stop - start), dtype=np.float64)
    if last > first:
        values[:, first - (start - offset):last - (start - offset)] = \
            drive[:, first:last]
    return values


def _local_gains(bank, start, stop, offset, margin: int = 0):
    """Output gains with at most Dmax/c earlier retarded pose history."""
    listener = active_listener.get()
    if listener is None:
        real = np.ascontiguousarray(bank.radiation_gain.real)
        return real, _native_quad(bank), 0
    if _fixed_listener_source(bank):
        gains = listener_gain(bank)
        return (np.ascontiguousarray(gains.real),
                np.ascontiguousarray(gains.imag), 0)
    first, _ = geometry_span(start, stop, margin, len(listener.positions))
    local = bank_window(bank, first, stop, offset)
    context = listener_window(listener, first, stop)
    gains = listener_gain_track(local, stop - first, context=context)
    trim = start - first
    real = np.ascontiguousarray(gains.real[:, trim:])
    imag = np.ascontiguousarray(gains.imag[:, trim:])
    return real, imag, stop - start


def _readout_gains(bank, n: int, span=None, offset: int = 0):
    if active_listener.get() is None:
        return _bank_readout_gains(bank, n)
    if span is None or span[1] - span[0] == n:
        return _full_gains(bank, n, offset)
    return _window_gains(bank, n, span, offset)


def _full_gains(bank, n: int, offset: int = 0):
    if _fixed_listener_source(bank):
        return _fixed_gains(bank, n, (0, n))
    local = _expanded_bank(bank, n, offset)
    gains = listener_gain_track(local, n)
    return np.ascontiguousarray(gains.real), np.ascontiguousarray(
        gains.imag), n


def _window_gains(bank, n: int, span, offset: int):
    listener = active_listener.get()
    if not _static_listener(listener) or not hasattr(
            bank.radiation_source, "poses"):
        return _full_gains(bank, n, offset)
    if _fixed_listener_source(bank):
        return _fixed_gains(bank, n, span)
    start, stop = span
    first, last = start - offset, stop - offset
    poses = tuple(track[first:last]
                  for track in bank.radiation_source.poses)
    source = replace(bank.radiation_source, poses=poses)
    local = replace(bank, radiation_source=source)
    gains = listener_gain_track(
        local, stop - start, listener.positions[start:stop])
    full = np.zeros((len(bank.frequency_hz), n), dtype=complex)
    full[:, start:stop] = gains
    return np.ascontiguousarray(full.real), np.ascontiguousarray(full.imag), n


def _expanded_bank(bank, n: int, offset: int):
    source = bank.radiation_source
    if not hasattr(source, "poses"):
        return bank
    indices = np.clip(np.arange(n) - offset, 0, len(source.poses[0]) - 1)
    poses = tuple(track[indices] for track in source.poses)
    return replace(bank, radiation_source=replace(source, poses=poses))


def _fixed_listener_source(bank) -> bool:
    listener = active_listener.get()
    source = bank.radiation_source
    tracks = getattr(source, "poses", None)
    return (listener is not None and listener._static_positions
            and tracks is not None and constant_source(source))


def _fixed_gains(bank, n: int, span):
    gains = listener_gain(bank)
    full = np.zeros((len(bank.frequency_hz), n), dtype=complex)
    start, stop = span
    full[:, start:stop] = gains[:, None]
    return np.ascontiguousarray(full.real), np.ascontiguousarray(
        full.imag), n


def _static_listener(listener) -> bool:
    positions = listener.positions
    return len(positions) <= 1 or np.allclose(positions, positions[0])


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
