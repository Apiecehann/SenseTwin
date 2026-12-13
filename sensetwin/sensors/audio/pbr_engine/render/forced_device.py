"""Transactional CUDA forced-audio rendering for supported friction banks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.constants import SR
from ..physics.modal_forced_coefficients import forced_coefficients
from ..physics.modal_forced_warp import forced_channels_device
from ..physics.posed_geometry import _TrackGeometry
from ..physics.posed_radiation import PosedRadiationSource
from ..physics.radiation_component_device import component_gain_device
from ..physics.radiation_geometry_device import moving_distance_device
from ..physics.radiation_readout_delay_warp import fused_modal_readout_delayed
from ..physics.radiation_surfaces import _surfaces
from .friction import _bank_window, _local_drive
from .friction_prepared import FrictionRenderError
from .listener import active_listener
from .rigid.pulse import _native_modes
from .windows import (
    bank_window, geometry_span, listener_window, receiver_sampler,
)


class DeviceUnsupported(Exception):
    """Request a caller-owned CPU fallback before device execution starts."""


@dataclass(frozen=True)
class DeviceAudio:
    """Private device output and the stream that owns its lifetime."""

    output: object
    stream: object


@dataclass(frozen=True)
class _DeviceWindow:
    bank: object
    drive: np.ndarray
    source: PosedRadiationSource
    surface: object
    listener: object
    start: int
    stop: int
    first: int


def render_banks_device(plans, audio, n_samples, *, stream=None) -> None:
    """Render supported banks transactionally on one explicit Torch stream."""
    try:
        torch, _ = _runtime()
        stream = _stream(torch, stream)
        listener = _required_listener()
        windows = _windows(plans, n_samples, listener)
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            outputs = [_enqueue(item, stream) for item in windows]
        stream.synchronize()
        values = [_host(item, output, stream)
                  for item, output in zip(windows, outputs)]
        _commit(windows, values, audio)
    except DeviceUnsupported:
        raise
    except (RuntimeError, ValueError, AssertionError) as error:
        raise FrictionRenderError(str(error)) from error


def _required_listener():
    listener = active_listener.get()
    if listener is None:
        raise DeviceUnsupported("device audio requires an active listener")
    return listener


def _runtime():
    try:
        import torch
        import warp as wp
    except ImportError as error:
        raise DeviceUnsupported("CUDA device audio dependencies unavailable") \
            from error
    if not torch.cuda.is_available() or wp.get_cuda_device_count() < 1:
        raise DeviceUnsupported("device audio requires CUDA")
    return torch, wp


def _stream(torch, stream):
    if stream is None:
        return torch.cuda.Stream()
    if not isinstance(stream, torch.cuda.Stream):
        raise ValueError("stream must be a Torch CUDA stream")
    return stream


def _windows(plans, n_samples, listener):
    windows = []
    for bank, drive, offset in plans:
        span = _bank_window(bank, drive, offset, n_samples)
        if span is None:
            continue
        start, stop, margin = span
        first, _ = geometry_span(start, stop, margin, len(listener.positions))
        local = bank_window(bank, first, stop, offset)
        source, surface = _component(local)
        context = listener_window(listener, first, stop)
        windows.append(_DeviceWindow(
            local, _local_drive(drive, offset, start, stop), source, surface,
            context, start, stop, first))
    return windows


def _component(bank):
    source = _posed_source(bank)
    return source, _leaf_surface(source)


def _posed_source(bank):
    source = bank.radiation_source
    if not isinstance(source, PosedRadiationSource):
        raise DeviceUnsupported("device audio requires PosedRadiationSource")
    _require_single_component(source)
    if not len(bank.frequency_hz):
        raise DeviceUnsupported("device audio requires at least one mode")
    return source


def _require_single_component(source):
    if len(source.poses) != 1 or len(source.base.apertures) != 1:
        raise DeviceUnsupported("device audio requires one source component")


def _leaf_surface(source):
    aperture = source.base.apertures[0]
    if aperture is None or np.any(source.base.fallback_amplitudes[0]):
        raise DeviceUnsupported("device audio does not support fallbacks")
    return _single_surface(aperture, source.base.frequencies)


def _single_surface(aperture, frequencies):
    surfaces = _surfaces(aperture, frequencies)
    if surfaces is None or len(surfaces) != 1:
        raise DeviceUnsupported("device audio requires one leaf surface")
    return surfaces[0]


def _enqueue(window, stream):
    source, surface = window.source, window.surface
    times = np.arange(window.stop - window.first, dtype=float) / SR
    receiver_at = receiver_sampler(window.listener)
    geometry = _TrackGeometry(
        source.poses[0], times, receiver_at(times), SR)
    distance = moving_distance_device(
        surface.points, window.listener.positions, times, receiver_at, SR,
        geometry)
    real, imag, delay = component_gain_device(
        surface, source.base.frequencies, source.base.blocks[0],
        source.base.scale, distance, SR)
    trim = window.start - window.first
    real, imag, delay = real[:, trim:], imag[:, trim:], delay[:, trim:]
    coefficients = _tensor(forced_coefficients(
        _native_modes(window.bank), SR))
    forcing = _tensor(window.drive)
    zeros = _zeros(len(window.bank.frequency_hz), coefficients)
    velocity, accel = forced_channels_device(
        coefficients, forcing, zeros, zeros)
    output = fused_modal_readout_delayed(
        (real, imag), velocity, accel, delay)
    return DeviceAudio(output, stream)


def _tensor(values):
    import torch as runtime

    return runtime.as_tensor(
        np.ascontiguousarray(values), dtype=runtime.float64, device="cuda")


def _zeros(count, like):
    import torch

    return torch.zeros(count, dtype=torch.float64, device=like.device)


def _host(window, output, stream):
    if output.stream != stream:
        raise ValueError("device audio stream ownership changed")
    values = output.output.detach().cpu().numpy()
    count = window.stop - window.start
    if values.shape != (count,):
        raise ValueError(
            f"device audio shape {values.shape} does not match {(count,)}")
    return values


def _validate(windows, values):
    for window, value in zip(windows, values):
        count = window.stop - window.start
        if value.shape != (count,) or not np.isfinite(value).all():
            raise ValueError("device audio must be finite with expected shape")


def _commit(windows, values, audio):
    _validate(windows, values)
    merged = audio.copy()
    for window, value in zip(windows, values):
        merged[window.start:window.stop] += value
    audio[...] = merged
