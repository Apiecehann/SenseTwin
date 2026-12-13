"""CUDA FP64 impact modal current-state channels on the Torch stream."""
from __future__ import annotations

import math
from numbers import Real

_RUNTIME = None


def _load_runtime():
    """Load optional GPU dependencies only when CUDA is requested."""
    global _RUNTIME
    if _RUNTIME is None:
        import torch
        import warp as wp

        if not torch.cuda.is_available() or wp.get_cuda_device_count() < 1:
            raise RuntimeError("impact modal channels require CUDA")
        from . import modal_impact_warp_kernels as kernels

        _RUNTIME = torch, wp, kernels
    return _RUNTIME


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _require_tensor(torch, value, name):
    _require(isinstance(value, torch.Tensor), f"{name} must be a tensor")
    _require(value.is_cuda, f"{name} must be a CUDA tensor")
    _require(value.dtype == torch.float64, f"{name} must be FP64")


def _validate_seating(torch, drive, seating):
    if seating is None:
        return
    _require_tensor(torch, seating, "seating")
    _require(seating.ndim == 1, "seating must have shape (T,)")
    _require(seating.shape[0] == drive.shape[1],
             "seating must have shape (T,)")
    _require(seating.device == drive.device,
             "seating and drive must be on the same CUDA device")


def _validate_sample_rate(sample_rate):
    _require(isinstance(sample_rate, Real), "sample_rate must be a scalar")
    _require(math.isfinite(sample_rate), "sample_rate must be finite")
    _require(sample_rate > 0.0, "sample_rate must be finite and positive")


def _validate(torch, modes, drive, seating, sample_rate):
    _require_tensor(torch, modes, "modes")
    _require_tensor(torch, drive, "drive")
    _require(modes.ndim == 2, "modes must have shape (M, 4)")
    _require(modes.shape[1] == 4, "modes must have shape (M, 4)")
    _require(drive.ndim == 2, "drive must have shape (M, T)")
    _require(modes.shape[0] == drive.shape[0],
             "modes and drive mode counts must match")
    _require(modes.shape[0] > 0, "mode counts must be positive")
    _require(drive.shape[1] > 0, "sample counts must be positive")
    _require(modes.device == drive.device,
             "modes and drive must be on the same CUDA device")
    _validate_seating(torch, drive, seating)
    _validate_sample_rate(sample_rate)


def impact_channels_device(modes, drive, seating, sample_rate):
    """Return CUDA FP64 ``(velocity, accel)`` channels of shape ``[M, T]``.

    ``modes`` rows are ``[hz, rt60, mass, real_gain]``. Mass and real gain
    are unused: callers supply the per-mode drive. Each mode has an
    independent state, updated as ``pole * state * seating + drive``.
    ``seating=None`` means all ones.

    These are current-state channels, not causal listener outputs: this
    primitive has no true propagation delay, so its transient readout must
    not be presented as listener-causal. Noncontiguous inputs are copied;
    there is no device synchronization or D2H transfer. Use :func:`to_host`
    for an explicit synchronized host copy.
    """
    torch, wp, kernels = _load_runtime()
    _validate(torch, modes, drive, seating, sample_rate)
    mode_count, sample_count = drive.shape
    device = modes.device
    if seating is None:
        seating = torch.ones((sample_count,), dtype=torch.float64,
                             device=device)
    values = tuple(value.contiguous() for value in (modes, drive, seating))
    velocity = torch.empty((mode_count, sample_count),
                           dtype=torch.float64, device=device)
    accel = torch.empty_like(velocity)
    warp_values = tuple(wp.from_torch(value, dtype=wp.float64)
                        for value in (*values, velocity, accel))
    with wp.ScopedStream(wp.stream_from_torch(
            torch.cuda.current_stream(device)),
            sync_enter=False, sync_exit=False):
        wp.launch(kernels.impact_channels, dim=mode_count,
                  inputs=[*warp_values, float(sample_rate)],
                  device=f"cuda:{device.index}")
    return velocity, accel


def to_host(channels):
    """Explicitly synchronize the current stream and copy channels to CPU."""
    torch, _, _ = _load_runtime()
    velocity, accel = channels
    with torch.cuda.device(velocity.device):
        stream = torch.cuda.current_stream(velocity.device)
        stream.synchronize()
    return (velocity.detach().cpu().numpy(),
            accel.detach().cpu().numpy())
