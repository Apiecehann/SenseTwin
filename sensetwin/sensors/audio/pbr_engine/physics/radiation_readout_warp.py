"""CUDA-only fused modal readout on the current Torch stream."""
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
            raise RuntimeError("fused modal readout requires CUDA")
        from . import radiation_readout_warp_kernels as kernels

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


def _validate(torch, real, imag, velocity, accel):
    for value, name in ((real, "gain real"), (imag, "gain imag"),
                        (velocity, "velocity"), (accel, "accel")):
        _require_tensor(torch, value, name)
    _require(velocity.ndim == 2 and accel.ndim == 2,
             "velocity and accel must have shape (M, T)")
    _require(velocity.shape == accel.shape,
             "velocity and accel shapes must match")
    _require(real.shape == imag.shape, "gain real and imag shapes must match")
    _require(real.ndim == 2, "gain must have shape (M, T) or (M, 1)")
    _require(real.shape[0] == velocity.shape[0],
             "gain and motion mode counts must match")
    _require(real.shape[1] in (1, velocity.shape[1]),
             "gain time dimension must be T or 1")
    _require(velocity.shape[0] > 0 and velocity.shape[1] > 0,
             "mode and sample counts must be positive")
    devices = {value.device for value in (real, imag, velocity, accel)}
    _require(len(devices) == 1, "all inputs must be on the same CUDA device")


def _prepare(torch, gain, velocity, accel, device):
    real, imag = _gain_pair(gain)
    _validate(torch, real, imag, velocity, accel)
    _require(device == real.device, "current device must match inputs")
    values = tuple(value.contiguous()
                   for value in (real, imag, velocity, accel))
    return values


def _warp_arrays(wp, values, device):
    return tuple(wp.from_torch(value, dtype=wp.float64) for value in values)


def _launch(torch, wp, kernels, arrays, out, partial, mode_count,
            sample_count, static_gain, device):
    block_count = (mode_count + kernels.MODE_BLOCK - 1) // kernels.MODE_BLOCK
    stride = 1 if static_gain else sample_count
    common = [*arrays[:4], partial, sample_count, mode_count, stride]
    stream = torch.cuda.current_stream(device)
    with wp.ScopedStream(wp.stream_from_torch(stream),
                         sync_enter=False, sync_exit=False):
        wp.launch(kernels.accumulate_mode_blocks,
                  dim=block_count * sample_count, inputs=common,
                  device=device)
        wp.launch(kernels.reduce_mode_blocks, dim=sample_count,
                  inputs=[partial, out, block_count], device=device)


def fused_modal_readout(gain, velocity, accel):
    """Return CUDA FP64 [T] readout without copies or synchronization.

    ``gain`` is a DeviceGainTrack or a ``(real, imag)`` CUDA FP64 pair.
    Both gains have shape [M, T] or [M, 1]; motion tensors have shape [M, T].
    Fixed mode blocks are reduced in ascending order on the current stream.
    """
    torch, wp, kernels = _load_runtime()
    device = torch.device("cuda", torch.cuda.current_device())
    values = _prepare(torch, gain, velocity, accel, device)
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
                f"cuda:{device.index}")
    return out


def to_host(out):
    """Explicitly synchronize the current stream and copy readout to CPU."""
    torch, _, _ = _load_runtime()
    with torch.cuda.device(out.device):
        stream = torch.cuda.current_stream(out.device)
        stream.synchronize()
        return out.detach().cpu().numpy()
