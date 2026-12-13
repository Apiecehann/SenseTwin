"""CUDA-only component radiation gain and representative delay."""
from __future__ import annotations

from ..core.constants import C_AIR
from .radiation_device import project_nodes_device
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


def _contract(track, frequencies, block, scale, prefactor):
    factor = frequencies * prefactor
    coefficient = block * factor[:, None]
    br = coefficient.real
    bi = coefficient.imag
    real = (track.real * br[:, None, :]
            - track.imag * bi[:, None, :]).sum(dim=0).T
    imag = (track.real * bi[:, None, :]
            + track.imag * br[:, None, :]).sum(dim=0).T
    return real * scale[:, None], imag * scale[:, None]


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

    The full projection stays on CUDA. Flags are asserted asynchronously and
    no distance validation, host gain transfer, or global synchronization is
    performed. Delay uses absolute-weight mean distance, falling back to the
    minimum distance when the absolute weight sum is near zero.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("device component gain requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        frequency, weight, modes, coefficient, gain_scale = _prepare(
            torch, surface, frequencies, block, scale, distance_handle, device)
        track = project_nodes_device(
            distance_handle.distances.T, frequency, weight, modes,
            full_modes=True)
        real, imag = _contract(track, frequency, coefficient, gain_scale,
                               surface.prefactor)
        delay = _representative_delay(
            torch, distance_handle.distances, weight, sample_rate,
            modes.shape[0])
        torch._assert_async((distance_handle.flags == 0).all(),
                            "device geometry contains invalid distances")
    return real, imag, delay
