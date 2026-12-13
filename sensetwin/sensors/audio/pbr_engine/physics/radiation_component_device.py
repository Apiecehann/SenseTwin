"""CUDA-only component radiation gain and representative delay."""
from __future__ import annotations

from ..core.constants import C_AIR
from .radiation_device import _load_runtime
from .radiation_budget import Budget, fp64_bytes
from .radiation_geometry_device import DeviceDistance


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _cuda_tensor(torch, value, dtype, name):
    _require(isinstance(value, torch.Tensor), f"{name} must be a tensor")
    _require(value.is_cuda, f"{name} must be a CUDA tensor")
    _require(value.dtype == dtype, f"{name} must have dtype {dtype}")


def _tensor(torch, value, dtype, device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype).contiguous()
    return torch.as_tensor(value, dtype=dtype, device=device).contiguous()


def _prepare_handle(torch, handle, device):
    _require(isinstance(handle, DeviceDistance),
             "distance_handle must be a DeviceDistance")
    _require(handle.device == device,
             "distance handle must use the current CUDA device")
    _require(handle.stream == torch.cuda.current_stream(device),
             "distance handle must use the current Torch stream")
    _cuda_tensor(torch, handle.distances, torch.float64, "distances")
    _cuda_tensor(torch, handle.flags, torch.int32, "flags")
    _require(handle.distances.ndim == 2,
             "distances must have shape (nodes, samples)")
    _require(handle.flags.shape == handle.distances.shape,
             "flags and distances shapes must match")
    _require(handle.distances.numel() > 0,
             "distances must contain nodes and samples")


def _prepare(torch, surface, frequencies, block, scale, handle, device):
    _prepare_handle(torch, handle, device)
    frequency = _tensor(torch, frequencies, torch.float64, device)
    weight = _tensor(torch, surface.weights, torch.float64, device)
    modes = _tensor(torch, surface.modes, torch.complex128, device)
    coefficient = _tensor(torch, block, torch.complex128, device)
    gain_scale = _tensor(torch, scale, torch.float64, device)
    _require(frequency.ndim == 1, "frequencies must be one-dimensional")
    _require(frequency.numel() > 0, "frequencies must not be empty")
    _require(modes.ndim == 2, "modes must have shape (modes, nodes)")
    _require(coefficient.ndim == 2, "block must have shape (frequency, mode)")
    mode_count = modes.shape[0]
    _require(mode_count > 0, "modes must not be empty")
    _require(coefficient.shape == (frequency.numel(), mode_count),
             "block must have shape (frequency, mode)")
    _require(gain_scale.shape == (mode_count,),
             "scale must have one value per mode")
    _require(weight.shape == (handle.distances.shape[0],),
             "weights must have one value per node")
    _require(modes.shape[1] == handle.distances.shape[0],
             "modes must have one column per node")
    return frequency, weight, modes, coefficient, gain_scale


def _buffers(torch, frequency_count, sample_count, mode_count, node_count,
             device):
    blocks = (node_count + 63) // 64
    partial = (mode_count, sample_count, blocks)
    return {
        "real": torch.empty((mode_count, sample_count),
                            dtype=torch.float64, device=device),
        "imag": torch.empty((mode_count, sample_count),
                            dtype=torch.float64, device=device),
        "partial_real": torch.empty(partial, dtype=torch.float64,
                                    device=device),
        "partial_imag": torch.empty(partial, dtype=torch.float64,
                                    device=device),
    }


def _estimate(frequency_count, sample_count, mode_count, node_count):
    blocks = (node_count + 63) // 64
    return Budget(device=fp64_bytes(
        (mode_count, sample_count), (mode_count, sample_count, blocks))
        * 2).checked()


def _launch(wp, kernels, arrays, buffers, sample_count, mode_count,
            node_count, device):
    distance, frequency, weight, mode_real, mode_imag = arrays[:5]
    coefficient_real, coefficient_imag = arrays[5:7]
    scale = arrays[7]
    blocks = (node_count + 63) // 64
    wp.launch(
        kernels.accumulate_component_partials,
        dim=mode_count * sample_count * blocks,
        inputs=[distance, frequency, weight, mode_real, mode_imag,
                coefficient_real, coefficient_imag, buffers["partial_real"],
                buffers["partial_imag"], sample_count, mode_count, blocks, 0.0,
                2.0 * 3.141592653589793 / C_AIR], device=device)
    wp.launch(
        kernels.reduce_component_partials, dim=mode_count * sample_count,
        inputs=[buffers["partial_real"], buffers["partial_imag"], scale,
                buffers["real"], buffers["imag"], mode_count, blocks],
        device=device)


def _representative_delay(torch, distances, weights, sample_rate, mode_count):
    magnitude = weights.abs()
    total = magnitude.sum()
    weighted = (distances * magnitude[:, None]).sum(dim=0)
    valid = total > torch.finfo(distances.dtype).eps
    denominator = torch.where(valid, total, torch.ones_like(total))
    representative = torch.where(valid, weighted / denominator,
                                 distances.amin(dim=0))
    rate = torch.as_tensor(sample_rate, dtype=distances.dtype,
                           device=distances.device)
    torch._assert_async(torch.isfinite(rate).logical_and(rate > 0).all(),
                        "sample_rate must be finite and positive")
    return (representative * rate / C_AIR).expand(mode_count, -1)


def component_gain_device(surface, frequencies, block, scale, distance_handle,
                          sample_rate):
    """Return CUDA FP64 component gain and representative delay.

    ``surface`` is an existing radiation surface; its weights and modes may be
    host or CUDA arrays. ``block[F, M]`` is complex128 and ``scale[M]`` is
    FP64. The returned real, imaginary, and delay tensors each have shape
    ``[M, T]`` and remain on the handle's current Torch stream.

    The fused 64-node partial reduction stays on CUDA and contracts each
    frequency block directly into mode-by-sample outputs. No F-by-T-by-C
    projection is allocated. Flags are asserted asynchronously and no distance
    validation, host gain transfer, or global synchronization is performed.
    Delay is the representative-delay approximation, not native parity.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("device component gain requires CUDA")
    torch, wp, _ = _load_runtime()
    from . import radiation_component_device_kernels as kernels

    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        frequency, weight, modes, coefficient, gain_scale = _prepare(
            torch, surface, frequencies, block, scale, distance_handle, device)
        frequency_count, sample_count = len(frequency), len(
            distance_handle.distances[0])
        mode_count, node_count = modes.shape
        _estimate(frequency_count, sample_count, mode_count, node_count)
        coefficient = coefficient * (
            frequency * surface.prefactor)[:, None]
        values = (distance_handle.distances, frequency, weight, modes,
                  coefficient, gain_scale)
        arrays = tuple(wp.from_torch(value) for value in (
            values[0], values[1], values[2], values[3].real.contiguous(),
            values[3].imag.contiguous(), values[4].real.contiguous(),
            values[4].imag.contiguous(), values[5]))
        buffers = _buffers(
            torch, frequency_count, sample_count, mode_count, node_count,
            device)
        warp_buffers = {name: wp.from_torch(value)
                        for name, value in buffers.items()}
        stream = wp.stream_from_torch(torch.cuda.current_stream(device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            _launch(wp, kernels, arrays, warp_buffers, sample_count,
                    mode_count, node_count, f"cuda:{device.index}")
        delay = _representative_delay(
            torch, distance_handle.distances, weight, sample_rate, mode_count)
        torch._assert_async((distance_handle.flags == 0).all(),
                            "device geometry contains invalid distances")
    return buffers["real"], buffers["imag"], delay
