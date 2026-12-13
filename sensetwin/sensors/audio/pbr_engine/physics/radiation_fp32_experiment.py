"""Opt-in experimental FP32 CUDA radiation geometry and signal chain.

This module is not used by production rendering. FP64 and CPU remain the
numerical authority. Inputs retain their public FP64 values at the boundary;
all experimental geometry, projection, gain, delay and readout arithmetic uses
FP32. Calls stay on the current Torch stream and do not synchronize.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..core.constants import C_AIR, PI
from .radiation_component_device import (
    _cuda_tensor, _representative_delay, _require, _tensor,
)
from .radiation_device import DeviceGainTrack
from .radiation_geometry_device import _scoped_launch
from .radiation_readout_delay_warp import _gain_pair, _validate_shapes

_RUNTIME = None


@dataclass(frozen=True)
class FP32Distance:
    """Experimental CUDA FP32 [node, sample] distances and flags."""

    distances: object
    flags: object
    device: object
    stream: object

    def validate(self):
        """Synchronize explicitly and reject flagged geometry."""
        import torch

        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.stream.synchronize()
            invalid = bool(self.flags.detach().cpu().any().item())
        if invalid:
            raise ValueError("FP32 geometry contains invalid distances")
        return self

    def to_host(self):
        """Synchronize explicitly and copy distances to NumPy."""
        import torch

        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.stream.synchronize()
            return self.distances.detach().cpu().numpy()


def _runtime():
    global _RUNTIME
    if _RUNTIME is None:
        import torch
        import warp as wp

        if not torch.cuda.is_available() or wp.get_cuda_device_count() < 1:
            raise RuntimeError("experimental FP32 radiation requires CUDA")
        from . import radiation_fp32_geometry_kernels as geometry
        from . import radiation_fp32_signal_kernels as signal

        _RUNTIME = torch, wp, geometry, signal
    return _RUNTIME


def _tensor32(torch, values, device):
    return torch.tensor(values, dtype=torch.float32,
                        device=device).contiguous()


def _warp_arrays(wp, values):
    return tuple(wp.from_torch(value) for value in values)


def moving_distance_fp32(points, receivers, times, receiver_at, sample_rate,
                         track_geometry, *, minimum_distance=0.0):
    """Return opt-in FP32 moving-source distances on the current stream."""
    from . import radiation_moving_geometry_warp as moving

    torch, wp, geometry, _ = _runtime()
    payload = moving._attempt_inputs(
        points, receivers, times, receiver_at, sample_rate, track_geometry,
        minimum_distance)
    _require(payload is not None, "moving FP32 geometry inputs are invalid")
    prepared, ratio = payload
    points, receiver, times, current, track = prepared
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        values = tuple(_tensor32(torch, value, device) for value in
                       (track, points, receiver, times, current, ratio))
        distances = torch.empty(current.shape, dtype=torch.float32,
                                device=device)
        flags = torch.zeros(current.shape, dtype=torch.int32, device=device)
        arrays = _warp_arrays(wp, values)
        outputs = _warp_arrays(wp, (distances, flags))
        stream = _scoped_launch(
            wp, torch, device, geometry.moving_distances_fp32,
            distances.numel(),
            list(arrays) + [sample_rate, minimum_distance] + list(outputs))
        return FP32Distance(distances, flags, device, stream)


def _prepare_signal(torch, surface, frequencies, weights, modes, handle,
                    device):
    _require(isinstance(handle, FP32Distance),
             "distance_handle must be an FP32Distance")
    _require(handle.device == device,
             "distance handle must use the current CUDA device")
    _require(handle.stream == torch.cuda.current_stream(device),
             "distance handle must use the current Torch stream")
    _cuda_tensor(torch, handle.distances, torch.float32, "distances")
    _cuda_tensor(torch, handle.flags, torch.int32, "flags")
    frequency = _tensor(torch, frequencies, torch.float32, device)
    weight = _tensor(torch, weights, torch.float32, device)
    mode = _tensor(torch, modes, torch.complex64, device)
    _require(handle.distances.ndim == 2 and handle.distances.numel() > 0,
             "distances must have shape (nodes, samples)")
    _require(handle.flags.shape == handle.distances.shape,
             "flags and distances shapes must match")
    _require(frequency.ndim == 1 and frequency.numel() > 0,
             "frequencies must be a nonempty vector")
    _require(mode.ndim == 2 and mode.shape[0] > 0,
             "modes must have shape (rows, nodes)")
    _require(mode.shape[1] == handle.distances.shape[0],
             "modes must have one column per node")
    _require(weight.shape == (handle.distances.shape[0],),
             "weights must have one value per node")
    return frequency, weight, mode


def _project_fp32(handle, frequency, weight, mode):
    torch, wp, _, signal = _runtime()
    sample_count, node_count = handle.distances.shape[1], mode.shape[1]
    rows = mode.shape[0]
    blocks = (node_count + signal.NODE_BLOCK - 1) // signal.NODE_BLOCK
    shape = (len(frequency), sample_count, rows)
    real = torch.empty(shape, dtype=torch.float32, device=handle.device)
    imag = torch.empty_like(real)
    partial_real = torch.empty((*shape, blocks), dtype=torch.float32,
                               device=handle.device)
    partial_imag = torch.empty_like(partial_real)
    distance_wp = wp.from_torch(handle.distances.T)
    arrays = _warp_arrays(wp, (frequency, weight, mode.real.contiguous(),
                              mode.imag.contiguous(), partial_real,
                              partial_imag))
    inputs = [distance_wp, *arrays, sample_count, rows, blocks,
              0.0, 2.0 * PI / C_AIR]
    stream = torch.cuda.current_stream(handle.device)
    with wp.ScopedStream(wp.stream_from_torch(stream),
                         sync_enter=False, sync_exit=False):
        wp.launch(signal.accumulate_node_partials,
                  dim=real.numel() * blocks, inputs=inputs,
                  device=f"cuda:{handle.device.index}")
        wp.launch(signal.reduce_node_partials, dim=real.numel(),
                  inputs=[partial_real, partial_imag, real, imag,
                          sample_count, rows, blocks],
                  device=f"cuda:{handle.device.index}")
    return DeviceGainTrack(real, imag, shape, handle.device, stream, "full")


def _contract(track, frequencies, block, scale, prefactor):
    """Contract an experimental full FP32 projection on the current stream."""
    factor = frequencies * prefactor
    coefficient = block * factor[:, None]
    br = coefficient.real
    bi = coefficient.imag
    real = (track.real * br[:, None, :]
            - track.imag * bi[:, None, :]).sum(dim=0).T
    imag = (track.real * bi[:, None, :]
            + track.imag * br[:, None, :]).sum(dim=0).T
    return real * scale[:, None], imag * scale[:, None]


def component_gain_fp32(surface, frequencies, block, scale, distance_handle,
                        sample_rate):
    """Return experimental FP32 component gain and representative delay."""
    torch, _, _, _ = _runtime()
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        frequency, weight, modes = _prepare_signal(
            torch, surface, frequencies, surface.weights, surface.modes,
            distance_handle, device)
        coefficient = _tensor(torch, block, torch.complex64, device)
        gain_scale = _tensor(torch, scale, torch.float32, device)
        _require(coefficient.shape == (len(frequency), len(modes)),
                 "block must have shape (frequency, mode)")
        _require(gain_scale.shape == (len(modes),),
                 "scale must have one value per mode")
        track = _project_fp32(distance_handle, frequency, weight, modes)
        real, imag = _contract(track, frequency, coefficient, gain_scale,
                               surface.prefactor)
        delay = _representative_delay(
            torch, distance_handle.distances, weight, sample_rate,
            len(modes))
        torch._assert_async((delay > 0.0).all(),
                            "FP32 delay underflow; use the FP64 path")
        torch._assert_async((distance_handle.flags == 0).all(),
                            "FP32 geometry contains invalid distances")
    return real, imag, delay


def _validate_readout(torch, gain, velocity, accel, delay):
    real, imag = _gain_pair(gain)
    values = (real, imag, velocity, accel, delay)
    for value in values:
        _cuda_tensor(torch, value, torch.float32, "readout input")
    _validate_shapes(real, imag, velocity, accel, delay, velocity.shape[1])
    _require(len({value.device for value in values}) == 1,
             "all inputs must use the same CUDA device")
    return tuple(value.contiguous() for value in values)


def fused_readout_fp32(gain, velocity, accel, delay_samples):
    """Return experimental FP32 representative-delay readout [T]."""
    torch, wp, _, signal = _runtime()
    device = torch.device("cuda", torch.cuda.current_device())
    values = _validate_readout(torch, gain, velocity, accel, delay_samples)
    mode_count, sample_count = values[2].shape
    blocks = (mode_count + signal.MODE_BLOCK - 1) // signal.MODE_BLOCK
    with torch.cuda.device(device):
        out = torch.empty(sample_count, dtype=torch.float32, device=device)
        partial = torch.empty((blocks, sample_count), dtype=torch.float32,
                              device=device)
        arrays = _warp_arrays(wp, values + (partial,))
        gain_stride = 1 if values[0].shape[1] == 1 else sample_count
        delay_stride = 1 if values[4].shape[1] == 1 else sample_count
        common = [*arrays, sample_count, mode_count,
                  gain_stride, delay_stride]
        stream = torch.cuda.current_stream(device)
        with wp.ScopedStream(wp.stream_from_torch(stream),
                             sync_enter=False, sync_exit=False):
            wp.launch(signal.accumulate_mode_partials,
                      dim=blocks * sample_count, inputs=common,
                      device=f"cuda:{device.index}")
            wp.launch(signal.reduce_mode_partials, dim=sample_count,
                      inputs=[partial, out, blocks],
                      device=f"cuda:{device.index}")
        valid_delay = torch.isfinite(delay_samples).logical_and(
            delay_samples > 0.0).all()
        torch._assert_async(
            valid_delay, "FP32 delay must be positive; use FP64 for zero")
    return out
