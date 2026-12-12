"""Bilateral continuous friction rendering through assembled group banks.

The source tangential force acts on member B; member A receives its reaction.
Local direct texture is opt-in; the default renders structural banks only.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.constants import SR
from ..core.friction_tracks import resample_friction_source
from .friction_geometry import contact_position, tangential_force
from .friction_prepared import (
    FrictionRenderError,
    PreparedFrictionRender,
    prepare_friction_source,
)
from .kernels.modes import statistical_power_sum
from .listener import active_listener, listener_gain_track, propagate_compact
from .pressure_budget import FULL_FIELD_POWER_SCALE, PressureBudgetMixin
from .rigid.pulse import (
    _bank_readout_gains,
    _gain_pointer,
    _native_modes,
    _native_quad,
)
from .spatial import _MIN_DISTANCE_M, _retarded_geometry

_NATIVE_TRACKS = "sdt_pbr_render_principled_bank_from_tracks"


class FrictionMixin:
    """Mechanism entry point for observations carrying friction sources."""

    def _render_friction_impact(self, obs, *, direct: bool | None = None):
        prepared = prepare_friction_source(self, obs, direct=direct)
        return prepared.render(self, obs)


def render_prepared_raw(renderer, prepared: PreparedFrictionRender,
                        direct: bool) -> tuple[np.ndarray, dict]:
    """Coherently render each source, then power-sum independent sources."""
    tracks = tuple(_render_source(renderer, item, direct)
                   for item in prepared.sources)
    audio = statistical_power_sum(tracks)
    if not len(audio):
        audio = np.zeros(prepared.n_samples, dtype=np.float64)
    return audio, dict(prepared.meta)


def _render_source(renderer, item, direct: bool) -> np.ndarray:
    audio = np.zeros(len(item.power_w), dtype=np.float64)
    active = np.flatnonzero(np.asarray(item.power_w) > 0.0)
    if not len(active):
        return audio
    span = int(active[0]), int(active[-1]) + 1
    audio += _bank_audio(renderer, item, span)
    if direct:
        audio += _direct_pressure(item)
    credit = _source_credit(item.source, item.position, len(audio))
    return PressureBudgetMixin._budget_pressure_scaled(audio, credit)


def _bank_audio(renderer, item, span) -> np.ndarray:
    audio = np.zeros(len(item.power_w), dtype=np.float64)
    for bank in item.banks:
        audio += _render_bank(renderer, bank.bank, bank.drive, span)
    return audio


def _render_bank(renderer, bank, drive: np.ndarray, span=None) -> np.ndarray:
    export = getattr(renderer.sdt_so, _NATIVE_TRACKS, None)
    if export is None:
        raise FrictionRenderError(
            f"Friction rendering requires native export {_NATIVE_TRACKS}"
        )
    n = drive.shape[1]
    modes = _native_modes(bank)
    real, imag, stride = _readout_gains(bank, n, span)
    audio = np.zeros(n, dtype=np.float64)
    code = export(
        modes, len(modes), _gain_pointer(_native_quad(bank)),
        _gain_pointer(real), _gain_pointer(imag), stride, drive, SR,
        audio, n,
    )
    if code:
        raise FrictionRenderError(
            f"Principled continuous bank returned {code}"
        )
    return audio


def _readout_gains(bank, n: int, span=None):
    if active_listener.get() is None:
        return _bank_readout_gains(bank, n)
    if span is None or span[1] - span[0] == n:
        return _full_gains(bank, n)
    return _window_gains(bank, n, span)


def _full_gains(bank, n: int):
    gains = listener_gain_track(bank, n)
    return np.ascontiguousarray(gains.real), np.ascontiguousarray(
        gains.imag), n


def _window_gains(bank, n: int, span):
    listener = active_listener.get()
    if not _static_listener(listener) or not hasattr(
            bank.radiation_source, "poses"):
        return _full_gains(bank, n)
    start, stop = span
    poses = tuple(track[start:stop]
                  for track in bank.radiation_source.poses)
    source = replace(bank.radiation_source, poses=poses)
    local = replace(bank, radiation_source=source)
    gains = listener_gain_track(
        local, stop - start, listener.positions[start:stop])
    full = np.zeros((len(bank.frequency_hz), n), dtype=complex)
    full[:, start:stop] = gains
    return np.ascontiguousarray(full.real), np.ascontiguousarray(full.imag), n


def _static_listener(listener) -> bool:
    positions = listener.positions
    return len(positions) <= 1 or np.allclose(positions, positions[0])


def _direct_pressure(item) -> np.ndarray:
    force = tangential_force(item.source)
    strength = _signed_force_magnitude(force)
    if active_listener.get() is None:
        return strength
    position = _geometry_position(item.source, item.position, len(strength))
    return propagate_compact(strength, position, len(strength))


def _signed_force_magnitude(force: np.ndarray) -> np.ndarray:
    dominant = np.argmax(np.abs(force), axis=1)
    signed = np.take_along_axis(force, dominant[:, None], axis=1)[:, 0]
    return np.sign(signed) * np.linalg.norm(force, axis=1)


def _source_credit(source, position, n: int) -> np.ndarray:
    power = np.asarray(source.power_w, dtype=np.float64)
    credit = power * FULL_FIELD_POWER_SCALE
    listener = active_listener.get()
    if listener is None:
        return credit
    geometry = _geometry_position(source, position, n)
    distance, _ = _retarded_geometry(geometry, listener, n)
    return credit / np.maximum(distance, _MIN_DISTANCE_M) ** 2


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
        sampled = resample_friction_source(source, obs.n_samples)
        credit += _source_credit(sampled, contact_position(sampled),
                                 obs.n_samples)
    return credit


def friction_credited_work(obs) -> float:
    """Continuous source work in joules, counted once per source."""
    return float(sum(
        np.sum(resample_friction_source(source, obs.n_samples).power_w) / SR
        for source in obs.friction_sources
    ))
