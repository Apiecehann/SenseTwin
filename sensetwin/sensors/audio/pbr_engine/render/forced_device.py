"""Transactional CUDA forced-audio rendering for supported friction banks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.constants import SR
from ..physics.modal_forced_coefficients import forced_coefficients
from ..physics.modal_forced_warp import forced_channels_device
from ..physics.posed_geometry import _TrackGeometry
from ..physics.posed_radiation import PosedRadiationSource
from ..physics.radiation_budget import Budget, fp64_bytes, require_batch
from ..physics.radiation_component_device import component_gain_device
from ..physics.radiation_geometry_device import moving_distance_device
from ..physics.radiation_readout_delay_warp import fused_modal_readout_delayed
from ..physics.radiation_surfaces import _surfaces
from .friction_prepared import FrictionRenderError
from .friction_windows import prepare_host_window
from .listener import active_listener
from .native_batch import numeric
from .rigid.pulse import _native_modes
from .windows import receiver_sampler

_MAX_WORKERS = 256


class DeviceUnsupported(Exception):
    """Request a caller-owned CPU fallback before device execution starts."""


@dataclass(frozen=True)
class DeviceAudio:
    """Private device output and the stream that owns its lifetime."""

    output: object
    stream: object


@dataclass(frozen=True)
class _DeviceWindow:
    host: object
    source: PosedRadiationSource
    surface: object
    drive: np.ndarray

    @property
    def bank(self):
        return self.host.bank

    @property
    def start(self):
        return self.host.start

    @property
    def stop(self):
        return self.host.stop

    @property
    def first(self):
        return self.host.first


def render_banks_device(plans, audio, n_samples, *, stream=None) -> None:
    """Render independent bank windows, then merge once in source order."""
    try:
        _render_banks(plans, audio, n_samples, stream)
    except DeviceUnsupported:
        raise
    except (RuntimeError, ValueError, AssertionError) as error:
        raise FrictionRenderError(_failure_detail(error)) from error


def _failure_detail(error):
    message = str(error)
    if "budget exceeded" in message:
        return (f"forced device audio backend=cuda device=cuda "
                f"budget={message}; reason={error!r}")
    markers = ("cuda", "warp", "kernel image", "device capability")
    if any(marker in message.lower() for marker in markers):
        return (f"forced device audio backend=cuda device=cuda "
                f"failed; reason={error!r}")
    return message


def _render_banks(plans, audio, n_samples, stream):
    torch, _ = _runtime()
    stream = _stream(torch, stream)
    listener = _required_listener()
    windows = _windows(plans, n_samples, listener)
    if not windows:
        return
    _preflight(windows, len(audio))
    workers = [torch.cuda.Stream(device=stream.device)
               for _ in windows]
    try:
        with torch.cuda.device(stream.device):
            outputs = [_enqueue_async(item, worker, stream, torch)
                       for item, worker in zip(windows, workers)]
            with torch.cuda.stream(stream):
                merged = _merge(windows, outputs, audio, stream, torch)
                stream.synchronize()
                values = merged.detach().cpu().numpy()
    except (RuntimeError, ValueError, AssertionError):
        _drain(torch, workers)
        raise
    _commit(windows, values, audio)


def _required_listener():
    listener = active_listener.get()
    if listener is None:
        raise DeviceUnsupported("device audio requires an active listener")
    return listener


def _runtime():
    try:
        import torch
        import warp as wp
        available = torch.cuda.is_available()
        devices = wp.get_cuda_device_count() if available else 0
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(
            "forced device audio backend=cuda device=cuda "
            f"unavailable; reason={error!r}") from error
    _check_cuda(available, devices)
    return torch, wp


def _check_cuda(available, devices):
    if devices < 1:
        raise RuntimeError(
            "forced device audio backend=cuda device=cuda unavailable; "
            f"reason=torch_available={available}, warp_devices={devices}")


def _stream(torch, stream):
    if stream is None:
        return torch.cuda.Stream()
    if not isinstance(stream, torch.cuda.Stream):
        raise ValueError("stream must be a Torch CUDA stream")
    return stream


def _windows(plans, n_samples, listener):
    windows = []
    for plan in plans:
        bank, drive, offset = plan[:3]
        host = prepare_host_window(
            bank, drive, offset, n_samples, listener=listener)
        if host is None:
            continue
        source, surface = _component(host.bank)
        windows.append(_DeviceWindow(host, source, surface, drive))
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


def _window_estimate(window):
    host = window.host
    nodes, samples = len(window.surface.points), host.geometry_count
    modes = len(window.bank.frequency_hz)
    blocks = (nodes + 63) // 64
    essential = fp64_bytes(
        (len(window.source.poses[0]), 7), (nodes, 3), (samples, 3), (samples,))
    geometry = essential + fp64_bytes(
        (nodes, samples), (nodes, samples), (samples,))
    geometry += 4 * nodes * samples
    component = 2 * fp64_bytes(
        (modes, samples), (modes, samples, blocks))
    motion = 4 * fp64_bytes((modes, samples))
    return Budget(host=fp64_bytes((samples, 3)),
                  device=geometry + component + motion)


def _preflight(windows, audio_count):
    if len(windows) > _MAX_WORKERS:
        raise RuntimeError("device worker budget exceeded")
    estimates = [_window_estimate(item).checked() for item in windows]
    estimates.append(Budget(device=fp64_bytes((audio_count,))))
    require_batch(estimates)


def _enqueue_async(window, worker, caller, torch):
    worker.wait_stream(caller)
    with torch.cuda.stream(worker):
        output = _enqueue(window, worker)
    caller.wait_stream(worker)
    return DeviceAudio(output.output, caller)


def _enqueue(window, stream):
    host, source, surface = window.host, window.source, window.surface
    times = numeric(700, [SR], [], host.geometry_count)
    context = host.listener_context()
    receiver_at = receiver_sampler(context)
    geometry = _TrackGeometry(
        source.poses[0], times, receiver_at(times), SR)
    distance = moving_distance_device(
        surface.points, context.positions, times, receiver_at, SR,
        geometry)
    real, imag, delay = component_gain_device(
        surface, source.base.frequencies, source.base.blocks[0],
        source.base.scale, distance, SR)
    trim = host.trim
    real, imag, delay = real[:, trim:], imag[:, trim:], delay[:, trim:]
    coefficients, forcing = _packed_forced(window)
    zeros = _zeros(len(host.bank.frequency_hz), coefficients)
    velocity, accel = forced_channels_device(
        coefficients, forcing, zeros, zeros)
    output = fused_modal_readout_delayed((real, imag), velocity, accel, delay)
    return DeviceAudio(output, stream)


def _packed_forced(window):
    import torch

    host = window.host
    coefficients = forced_coefficients(_native_modes(host.bank), SR)
    forcing = host.drive(window.drive)
    packed = np.ascontiguousarray(np.concatenate((
        coefficients.reshape(-1), forcing.reshape(-1))))
    tensor = torch.as_tensor(packed, dtype=torch.float64, device="cuda")
    first = coefficients.size
    coefficient = tensor[:first].view(coefficients.shape)
    drive = tensor[first:].view(forcing.shape)
    return coefficient, drive


def _zeros(count, like):
    import torch

    return torch.zeros(count, dtype=torch.float64, device=like.device)


def _merge(windows, outputs, audio, stream, torch):
    merged = torch.as_tensor(
        audio, dtype=torch.float64, device=stream.device)
    for item, output in zip(windows, outputs):
        merged[item.start:item.stop] += output.output
    return merged


def _drain(torch, streams):
    for stream in streams:
        stream.synchronize()


def _validate(windows, values):
    for window in windows:
        _validate_window(window, values)


def _validate_window(window, values):
    value = values[window.start:window.stop]
    if value.shape != (window.stop - window.start,):
        raise ValueError("device audio must have the expected shape")
    if not np.isfinite(value).all():
        raise ValueError("device audio must be finite with expected shape")


def _commit(windows, values, audio):
    _validate(windows, values)
    audio[...] = values
