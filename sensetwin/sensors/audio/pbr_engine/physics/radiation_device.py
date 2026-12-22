"""Device-only absolute-phase radiation contraction using Torch and Warp."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.constants import C_AIR, PI
from .radiation_kernel import ABSOLUTE_PHASE, _phase_offset

_RUNTIME = None


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _load_runtime():
    """Load CUDA dependencies lazily, raising a clear error if unavailable."""
    global _RUNTIME
    if _RUNTIME is None:
        import torch
        import warp as wp

        if not torch.cuda.is_available() or wp.get_cuda_device_count() < 1:
            raise RuntimeError("device radiation projection requires CUDA")
        from . import radiation_warp_kernels as kernels

        _RUNTIME = torch, wp, kernels
    return _RUNTIME


def _as_tensor(torch, values, dtype, device):
    if isinstance(values, torch.Tensor):
        return values.to(device=device, dtype=dtype).contiguous()
    return torch.as_tensor(values, dtype=dtype, device=device)


def _validate_shapes(distance, frequency, weight, modes):
    _require(distance.ndim == 2, "distances must have shape (samples, nodes)")
    _require(frequency.ndim == 1, "frequencies must be one-dimensional")
    _require(weight.shape == (distance.shape[1],),
             "weights must have one value per node")
    _require(modes.ndim == 2 and modes.shape[1] == distance.shape[1],
             "modes must have shape (rows, nodes)")


def _prepare(torch, distances, frequencies, weights, modes, device):
    distance = _as_tensor(torch, distances, torch.float64, device)
    frequency = _as_tensor(torch, frequencies, torch.float64, device)
    weight = _as_tensor(torch, weights, torch.float64, device)
    mode = _as_tensor(torch, modes, torch.complex128, device)
    _validate_shapes(distance, frequency, weight, mode)
    return distance, frequency, weight, mode


def _explicit_kind(full_modes):
    return "full" if full_modes else "diagonal"


def _inferred_kind(frequency_count, mode_rows):
    return "diagonal" if mode_rows == frequency_count else "full"


def _mode_kind(mode, frequency_count, full_modes):
    if full_modes is not None:
        return _explicit_kind(full_modes)
    return _inferred_kind(frequency_count, mode.shape[0])


def _validate_kind(mode, frequency_count, kind):
    if kind != "diagonal":
        return
    _require(mode.shape[0] == frequency_count,
             "diagonal modes need one row per frequency")


def _warp_input(wp, value, device):
    if value.is_cuda:
        return wp.from_torch(value, dtype=wp.float64), None
    host = np.ascontiguousarray(value.detach().numpy(), dtype=np.float64)
    return wp.array(host, dtype=wp.float64, device=device), host


def _warp_arrays(wp, prepared, device):
    arrays = []
    hosts = []
    for value in prepared:
        array, host = _warp_input(wp, value, device)
        arrays.append(array)
        hosts.append(host)
    return arrays, tuple(host for host in hosts if host is not None)


def _output_shape(frequency_count, sample_count, mode_rows, kind):
    shape = (frequency_count, sample_count)
    return shape if kind == "diagonal" else shape + (mode_rows,)


@dataclass(frozen=True)
class DeviceGainTrack:
    """CUDA FP64 structure-of-arrays output and its stream lifetime."""

    real: object
    imag: object
    shape: tuple
    device: object
    stream: object
    mode_kind: str
    host_sources: tuple = field(default=(), repr=False, compare=False)

    def to_host(self):
        """Synchronize this track's stream and return complex128 NumPy."""
        import torch

        with torch.cuda.device(self.device):
            with torch.cuda.stream(self.stream):
                self.stream.synchronize()
                real = self.real.detach().cpu().numpy()
                imag = self.imag.detach().cpu().numpy()
        from .radiation_warp_host import complex_array

        return complex_array(real, imag)


def _allocate(torch, prepared, shape, kind, device):
    distance, frequency, _, modes = prepared
    frequency_count, sample_count = len(frequency), len(distance)
    nodes = distance.shape[1]
    rows = 1 if kind == "diagonal" else modes.shape[0]
    blocks = (nodes + 63) // 64
    partial = (frequency_count, sample_count, rows, blocks)
    out_shape = shape if len(shape) == 3 else shape + (1,)
    return {
        "real": torch.empty(out_shape, dtype=torch.float64, device=device),
        "imag": torch.empty(out_shape, dtype=torch.float64, device=device),
        "partial_real": torch.empty(
            partial, dtype=torch.float64, device=device),
        "partial_imag": torch.empty(
            partial, dtype=torch.float64, device=device),
    }


def _launch(wp, kernels, arrays, buffers, distance, rows, kind, device):
    distance_wp, frequency_wp, weight_wp, mode_real, mode_imag = arrays
    real, imag = buffers["real"], buffers["imag"]
    partial_real = buffers["partial_real"]
    partial_imag = buffers["partial_imag"]
    sample_count, node_count = distance.shape
    frequency_count = len(frequency_wp)
    rows = 1 if kind == "diagonal" else rows
    blocks = (node_count + 63) // 64
    frequency_modes = int(kind == "diagonal")
    wp.launch(
        kernels.accumulate_partials,
        dim=frequency_count * sample_count * rows * blocks,
        inputs=[distance_wp, frequency_wp, weight_wp, mode_real,
                mode_imag, partial_real, partial_imag, sample_count, rows,
                blocks, frequency_modes, _phase_offset(ABSOLUTE_PHASE),
                2.0 * PI / C_AIR],
        device=device,
    )
    wp.launch(
        kernels.reduce_partials,
        dim=frequency_count * sample_count * rows,
        inputs=[partial_real, partial_imag, real, imag, sample_count, rows,
                blocks],
        device=device,
    )


def _visible(buffer, kind):
    return buffer if kind == "full" else buffer[..., 0]


def project_nodes_device(distances, frequencies, weights, modes, *,
                         full_modes=None):
    """Project nodes entirely on the current CUDA stream.

    ``modes[C, N]`` gives ``[F, T, C]`` output. ``modes[F, N]`` gives
    diagonal ``[F, T]`` output. When ``C == F``, pass ``full_modes=True``
    (or ``False`` for diagonal) to resolve the otherwise ambiguous shape.
    """
    torch, wp, kernels = _load_runtime()
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        prepared = _prepare(
            torch, distances, frequencies, weights, modes, device)
        distance, frequency, _, mode = prepared
        kind = _mode_kind(mode, len(frequency), full_modes)
        _validate_kind(mode, len(frequency), kind)
        shape = _output_shape(len(frequency), len(distance), len(mode), kind)
        stream = torch.cuda.current_stream(device)
        warp_stream = wp.stream_from_torch(stream)
        buffers = _allocate(torch, prepared, shape, kind, device)
        warp_buffers = {
            name: wp.from_torch(value, dtype=wp.float64)
            for name, value in buffers.items()
        }
        inputs = prepared[:3] + (mode.real.contiguous(),
                                 mode.imag.contiguous())
        arrays, hosts = _warp_arrays(
            wp, inputs, wp.get_device(f"cuda:{device.index}"))
        with wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False):
            _launch(wp, kernels, arrays, warp_buffers, distance, len(mode),
                    kind, f"cuda:{device.index}")
        return DeviceGainTrack(
            real=_visible(buffers["real"], kind),
            imag=_visible(buffers["imag"], kind), shape=shape,
            device=device, stream=stream, mode_kind=kind, host_sources=hosts)
