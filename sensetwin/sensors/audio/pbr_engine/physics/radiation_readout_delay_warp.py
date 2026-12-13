"""CUDA-only fused representative-delay modal readout."""
from __future__ import annotations

from .radiation_device import DeviceGainTrack

_RUNTIME = None


def _load_runtime():
    """Load Torch, Warp, and kernels only when CUDA is requested."""
    global _RUNTIME
    if _RUNTIME is None:
        import torch
        import warp as wp

        if not torch.cuda.is_available() or wp.get_cuda_device_count() < 1:
            raise RuntimeError("delayed fused modal readout requires CUDA")
        from . import radiation_readout_delay_warp_kernels as kernels

        _RUNTIME = torch, wp, kernels
    return _RUNTIME


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _require_tensor(torch, value, name):
    _require(isinstance(value, torch.Tensor), f"{name} must be a tensor")
    _require(value.is_cuda, f"{name} must be a CUDA tensor")
    _require(value.dtype == torch.float64, f"{name} must be FP64")


def _gain_pair(gain):
    if isinstance(gain, DeviceGainTrack):
        return gain.real, gain.imag
    _require(isinstance(gain, (tuple, list)),
             "gain must be DeviceGainTrack or (real, imag)")
    _require(len(gain) == 2, "gain must contain real and imag tensors")
    return gain


def _validate_motion(velocity, accel, sample_count):
    _require(velocity.ndim == 2 and accel.ndim == 2,
             "velocity and accel must have shape (M, T)")
    _require(velocity.shape == accel.shape,
             "velocity and accel shapes must match")
    _require(velocity.shape[0] > 0 and sample_count > 0,
             "mode and sample counts must be positive")


def _validate_gain(real, imag, velocity, sample_count):
    _require(real.shape == imag.shape, "gain real and imag shapes must match")
    _require(real.ndim == 2, "gain must have shape (M, T) or (M, 1)")
    _require(real.shape[0] == velocity.shape[0],
             "gain and motion mode counts must match")
    _require(real.shape[1] in (1, sample_count),
             "gain time dimension must be T or 1")


def _validate_delay(delay, velocity, sample_count):
    _require(delay.ndim == 2, "delay must have shape (M, T) or (M, 1)")
    _require(delay.shape[0] == velocity.shape[0],
             "delay and motion mode counts must match")
    _require(delay.shape[1] in (1, sample_count),
             "delay time dimension must be T or 1")


def _validate_shapes(real, imag, velocity, accel, delay, sample_count):
    _validate_motion(velocity, accel, sample_count)
    _validate_gain(real, imag, velocity, sample_count)
    _validate_delay(delay, velocity, sample_count)


def _validate(torch, real, imag, velocity, accel, delay):
    for value, name in ((real, "gain real"), (imag, "gain imag"),
                        (velocity, "velocity"), (accel, "accel"),
                        (delay, "delay_samples")):
        _require_tensor(torch, value, name)
    _validate_shapes(real, imag, velocity, accel, delay, velocity.shape[1])
    devices = {value.device for value in (real, imag, velocity, accel, delay)}
    _require(len(devices) == 1, "all inputs must be on the same CUDA device")
    torch._assert_async(torch.isfinite(delay).logical_and(delay >= 0).all(),
                        "delay_samples must be finite and nonnegative")


def _prepare(torch, gain, velocity, accel, delay, device):
    real, imag = _gain_pair(gain)
    _validate(torch, real, imag, velocity, accel, delay)
    _require(device == real.device, "current device must match inputs")
    return tuple(value.contiguous()
                 for value in (real, imag, velocity, accel, delay))


def _warp_arrays(wp, values, device):
    return tuple(wp.from_torch(value, dtype=wp.float64) for value in values)


def _launch(torch, wp, kernels, arrays, out, partial, mode_count,
            sample_count, static_gain, static_delay, device):
    block_count = (mode_count + kernels.MODE_BLOCK - 1) // kernels.MODE_BLOCK
    gain_stride = 1 if static_gain else sample_count
    delay_stride = 1 if static_delay else sample_count
    common = [*arrays[:5], partial, sample_count, mode_count,
              gain_stride, delay_stride]
    stream = torch.cuda.current_stream(device)
    with wp.ScopedStream(wp.stream_from_torch(stream),
                         sync_enter=False, sync_exit=False):
        wp.launch(kernels.accumulate_mode_blocks,
                  dim=block_count * sample_count, inputs=common,
                  device=device)
        wp.launch(kernels.reduce_mode_blocks, dim=sample_count,
                  inputs=[partial, out, block_count], device=device)


def fused_modal_readout_delayed(gain, velocity, accel, delay_samples):
    """Return CUDA FP64 [T] readout without copies or synchronization.

    ``gain`` is a DeviceGainTrack or a ``(real, imag)`` CUDA FP64 pair.
    Both gains have shape [M, T] or [M, 1]; motion tensors have shape [M, T].
    ``delay_samples`` has shape [M, T] or [M, 1] and gives representative
    propagation delay in sample units. Each mode samples velocity and accel
    at ``t - delay`` using FP64 linear interpolation; negative source times
    contribute zero. Fixed 64-mode blocks are reduced in ascending order on
    the current Torch stream. Delay validity is asserted asynchronously on
    the device; errors surface on stream synchronization or ``to_host``.

    This is a representative-delay approximation, not an exact per-node
    retarded-state reconstruction. Fractional linear interpolation can leak
    an impulse into the sample immediately before its exact arrival (at
    most one sample of pre-ringing); integer delays remain strictly causal.
    Spatially varying arrival times within a mode are not modeled.
    """
    torch, wp, kernels = _load_runtime()
    device = torch.device("cuda", torch.cuda.current_device())
    values = _prepare(torch, gain, velocity, accel, delay_samples, device)
    mode_count, sample_count = values[2].shape
    block_count = (mode_count + kernels.MODE_BLOCK - 1) // kernels.MODE_BLOCK
    with torch.cuda.device(device):
        out = torch.empty(sample_count, dtype=torch.float64, device=device)
        partial = torch.empty((block_count, sample_count),
                              dtype=torch.float64, device=device)
        arrays = _warp_arrays(wp, values, f"cuda:{device.index}")
        buffers = _warp_arrays(wp, (out, partial), f"cuda:{device.index}")
        _launch(torch, wp, kernels, arrays, buffers[0], buffers[1],
                mode_count, sample_count, values[0].shape[1] == 1,
                values[4].shape[1] == 1, f"cuda:{device.index}")
    return out


def to_host(out):
    """Explicitly synchronize the current stream and copy readout to CPU."""
    torch, _, _ = _load_runtime()
    with torch.cuda.device(out.device):
        stream = torch.cuda.current_stream(out.device)
        stream.synchronize()
        return out.detach().cpu().numpy()
