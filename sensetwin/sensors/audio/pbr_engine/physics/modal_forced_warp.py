"""CUDA FP64 forced-ZOH current-state channels on the Torch stream."""
from __future__ import annotations

_RUNTIME = None


def _load_runtime():
    """Load optional GPU dependencies only when CUDA is requested."""
    global _RUNTIME
    if _RUNTIME is None:
        import torch
        import warp as wp

        if not torch.cuda.is_available() or wp.get_cuda_device_count() < 1:
            raise RuntimeError("forced modal channels require CUDA")
        from . import modal_forced_warp_kernels as kernels

        _RUNTIME = torch, wp, kernels
    return _RUNTIME


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _require_tensor(torch, value, name):
    _require(isinstance(value, torch.Tensor), f"{name} must be a tensor")
    _require(value.is_cuda, f"{name} must be a CUDA tensor")
    _require(value.dtype == torch.float64, f"{name} must be FP64")


def _validate(torch, coefficients, forcing, initial_q, initial_v):
    for value, name in ((coefficients, "coefficients"),
                         (forcing, "forcing"), (initial_q, "initial_q"),
                         (initial_v, "initial_v")):
        _require_tensor(torch, value, name)
    modes, samples = forcing.shape if forcing.ndim == 2 else (0, 0)
    _require(coefficients.ndim == 2 and coefficients.shape[1] == 8,
             "coefficients must have shape (M, 8)")
    _require(forcing.ndim == 2, "forcing must have shape (M, T)")
    _require(coefficients.shape[0] == modes and modes > 0 and samples > 0,
             "mode counts must match and counts must be positive")
    _require(initial_q.shape == (modes,) and initial_v.shape == (modes,),
             "initial_q and initial_v must have shape (M,)")
    device = coefficients.device
    _require(all(value.device == device for value in
                 (forcing, initial_q, initial_v)),
             "all inputs must be on the same CUDA device")


def _input_finite_mask(torch, values):
    mask = torch.ones((), dtype=torch.bool, device=values[0].device)
    for value in values:
        mask = torch.logical_and(mask, torch.isfinite(value).all())
    return mask


def forced_channels_device(coefficients, forcing, initial_q, initial_v):
    """Return CUDA FP64 ``(velocity, accel)`` channels of shape ``[M, T]``.

    ``coefficients`` columns are ``[a00, a01, a10, a11, input_q,
    input_v, omega, gamma]``. Each sample advances q/v with the current
    forced-ZOH input before reading out velocity and acceleration.

    These are current-state channels, not causal listener outputs: this
    primitive has no true propagation delay, so its transient readout must
    not be presented as listener-causal. Inputs are copied only if
    noncontiguous; there is no device synchronization or D2H transfer.
    Use :func:`to_host` for an explicit synchronized host copy; it also
    reports non-finite inputs or generated channels at that boundary.
    """
    torch, wp, kernels = _load_runtime()
    _validate(torch, coefficients, forcing, initial_q, initial_v)
    mode_count, sample_count = forcing.shape
    device = coefficients.device
    values = tuple(value.contiguous() for value in
                   (coefficients, forcing, initial_q, initial_v))
    velocity = torch.empty((mode_count, sample_count),
                           dtype=torch.float64, device=device)
    accel = torch.empty_like(velocity)
    warp_values = tuple(wp.from_torch(value, dtype=wp.float64)
                        for value in (*values, velocity, accel))
    with wp.ScopedStream(wp.stream_from_torch(
            torch.cuda.current_stream(device)),
            sync_enter=False, sync_exit=False):
        wp.launch(kernels.forced_channels, dim=mode_count,
                  inputs=warp_values, device=f"cuda:{device.index}")
    velocity._forced_input_finite = _input_finite_mask(torch, values)
    return velocity, accel


def to_host(channels):
    """Synchronize, reject non-finite work, and copy channels to CPU."""
    torch, _, _ = _load_runtime()
    velocity, accel = channels
    with torch.cuda.device(velocity.device):
        stream = torch.cuda.current_stream(velocity.device)
        stream.synchronize()
    _require_host_finite(torch, velocity, accel)
    return (velocity.detach().cpu().numpy(),
            accel.detach().cpu().numpy())


def _require_host_finite(torch, velocity, accel):
    mask = getattr(velocity, "_forced_input_finite", None)
    if mask is not None and not bool(mask.item()):
        raise ValueError("forced modal inputs must be finite")
    if not all(bool(torch.isfinite(value).all().item())
               for value in (velocity, accel)):
        raise ValueError("forced modal channels must be finite")
