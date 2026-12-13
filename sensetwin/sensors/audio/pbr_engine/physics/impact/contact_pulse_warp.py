"""Device-only CUDA FP64 preparation of native contact pulse tables."""
from __future__ import annotations

import math
from numbers import Integral, Real
from typing import NamedTuple

_RUNTIME = None
_FIR_CACHE = {}


class ContactPulseResult(NamedTuple):
    force: object
    derivative: object
    counts: object
    valid: object


def _load_runtime():
    """Load optional GPU dependencies only for a CUDA request."""
    global _RUNTIME
    if _RUNTIME is None:
        import torch
        import warp as wp

        if not torch.cuda.is_available() or wp.get_cuda_device_count() < 1:
            raise RuntimeError("contact pulse preparation requires CUDA")
        from . import contact_pulse_warp_kernels as kernels

        _RUNTIME = torch, wp, kernels
    return _RUNTIME


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _validate(torch, rows, stride, sample_rate):
    _require(isinstance(rows, torch.Tensor), "rows must be a tensor")
    _require(rows.is_cuda, "rows must be a CUDA tensor")
    _require(rows.dtype == torch.float64, "rows must be FP64")
    _require(rows.ndim == 2 and rows.shape[1] == 6,
             "rows must have shape (E, 6)")
    _require(isinstance(stride, Integral) and not isinstance(stride, bool),
             "stride must be an integer")
    _require(1 <= stride <= 2**31 - 1, "stride must be a positive int32")
    _require(isinstance(sample_rate, Real)
             and not isinstance(sample_rate, bool),
             "sample_rate must be a scalar")
    _require(math.isfinite(sample_rate) and sample_rate > 0.0,
             "sample_rate must be finite and positive")


def _fir_taps(oversample):
    """Evaluate the authoritative Blackman-windowed sinc formula."""
    length = 96 * oversample + 1
    taps = []
    total = 0.0
    for index in range(length):
        x = (index - length // 2) / float(oversample)
        phase = 2.0 * math.pi * index / (length - 1)
        window = 0.42 - 0.5 * math.cos(phase) + 0.08 * math.cos(2.0 * phase)
        sinc = (0.89 if x == 0.0
                else math.sin(0.89 * math.pi * x) / (math.pi * x))
        tap = window * sinc
        taps.append(tap)
        total += tap
    return [tap / total for tap in taps]


def _fir_arrays(wp, device):
    """Cache both FIR vectors, uploading each only once per CUDA device."""
    key = str(device)
    if key not in _FIR_CACHE:
        taps8, taps16 = _fir_taps(8), _fir_taps(16)
        _FIR_CACHE[key] = (
            wp.array(taps8, dtype=wp.float64, device=device),
            wp.array(taps16, dtype=wp.float64, device=device),
        )
    return _FIR_CACHE[key]


def contact_pulse_device(rows, stride, sample_rate):
    """Prepare independent contact pulse and derivative tables on CUDA.

    ``rows`` has shape ``[E, 6]`` with columns ``[time_s, velocity_m_s,
    mass_eff_kg, k_hertz, diss_hc, tau_c_s]``. The last column is retained
    for row-layout compatibility but does not affect native integration.
    Public native pulse jobs require finite, nonnegative event times.
    Results are ``force`` and ``derivative`` ``[E, stride]`` FP64, ``counts``
    int32 ``[E]``, and ``valid`` bool ``[E]``. Outputs start zero-filled;
    invalid events remain zero with count zero and validity false.

    All row inspection and validation use host metadata. Noncontiguous rows
    are made contiguous on device. The two launches use the caller's Torch
    stream, and neither rows nor outputs are copied to the host. Scratch is
    allocated on that stream, so its caching-allocator lifetime remains safe.
    """
    torch, wp, kernels = _load_runtime()
    _validate(torch, rows, stride, sample_rate)
    stride = int(stride)
    device = rows.device
    rows = rows.contiguous()
    force = torch.zeros((len(rows), stride), dtype=torch.float64,
                        device=device)
    derivative = torch.zeros_like(force)
    counts = torch.zeros((len(rows),), dtype=torch.int32, device=device)
    valid = torch.zeros((len(rows),), dtype=torch.bool, device=device)
    if len(rows) == 0:
        return ContactPulseResult(force, derivative, counts, valid)
    trace_frames = max(0, stride - 98) * 16
    trace = torch.empty((len(rows), trace_frames), dtype=torch.float64,
                        device=device)
    slope = torch.empty((len(rows), trace_frames + 1), dtype=torch.float64,
                        device=device)
    metadata = torch.empty((len(rows), 2), dtype=torch.int32, device=device)
    warp_device = f"cuda:{device.index}"
    values = [wp.from_torch(value) for value in (
        rows, trace, slope, metadata, force, derivative, counts, valid)]
    stream = wp.stream_from_torch(torch.cuda.current_stream(device))
    with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
        fir8, fir16 = _fir_arrays(wp, warp_device)
        wp.launch(kernels.integrate_events, dim=len(rows), device=warp_device,
                  inputs=[values[0], values[1], values[2], values[3],
                          values[6], values[7], float(sample_rate), stride])
        wp.launch(kernels.decimate_events, dim=len(rows),
                  device=warp_device,
                  inputs=[values[1], values[3], values[2], values[4],
                          values[5], values[6], values[7], fir8, fir16])
    return ContactPulseResult(force, derivative, counts, valid)
