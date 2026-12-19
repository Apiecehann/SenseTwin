"""Standalone CUDA FP64 deterministic SDT LuGre contact/state recurrence.

The oracle is the explicit upstream SDT snapshot
``0509de418e7bebc8b37866b3b4458e0acc8cf1f4`` (``SDT_ver 83.0.0``).
This checkout has no Open Audio Benchmark submodule lock, so parity with an
unavailable production object is neither claimed nor implied.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple

_RUNTIME = None
_PARAM_NAMES = (
    "k_static", "k_dynamic", "stribeck_vel", "break_away",
    "bristle_stiffness", "bristle_dissipation", "viscosity", "noisiness",
)


class LugreState(NamedTuple):
    """Checkpoint: resonator rows/scalars and contact/filter scalars.

    Resonator row zero is the guide; remaining rows are body modes. Columns
    are previous position, current position, velocity and accumulated force.
    Scalars are bristle displacement, contact energy, quasi-static force and
    the radiation highpass's two integrator states. A checkpoint must be used
    with the same modal rows, friction parameters and sample rate. Native SDT
    frictionless voices have no checkpoint semantics; this GPU primitive keeps
    a supplied checkpoint unchanged as its explicit silent-path behavior.
    """

    resonators: object
    scalars: object


class LugreResult(NamedTuple):
    """Radiated audio plus the complete device-resident continuation state."""

    audio: object
    state: LugreState


def _require_cuda(torch, warp):
    if not torch.cuda.is_available():
        raise RuntimeError("LuGre voice requires CUDA")
    if warp.get_cuda_device_count() < 1:
        raise RuntimeError("LuGre voice requires CUDA")


def _load_runtime():
    """Load optional GPU dependencies only for a CUDA request."""
    global _RUNTIME
    if _RUNTIME is None:
        import torch
        import warp as wp

        _require_cuda(torch, wp)
        from . import lugre_warp_kernels as kernels

        _RUNTIME = torch, wp, kernels
    return _RUNTIME


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _require_tensor(torch, value, name, ndim):
    _require(isinstance(value, torch.Tensor), f"{name} must be a tensor")
    _require(value.is_cuda, f"{name} must be a CUDA tensor")
    _require(value.dtype == torch.float64, f"{name} must be FP64")
    _require(value.ndim == ndim, f"{name} must have {ndim} dimensions")


def _validate_metadata(torch, slip, normal, modes, initial, mode_count):
    _require_tensor(torch, slip, "slip_vel_m_s", 1)
    _require_tensor(torch, normal, "normal_force_n", 1)
    _require_tensor(torch, modes, "modes", 2)
    _require(slip.shape == normal.shape, "input lengths must match")
    _require(slip.shape[0] >= 1, "sample count must be positive")
    _require(modes.shape == (mode_count, 4),
             "modes must have shape (M, 4)")
    _require(slip.device == normal.device == modes.device,
             "inputs must share one CUDA device")
    if initial is not None:
        _validate_initial(torch, initial, mode_count, modes.device)


def _validate_initial(torch, initial, mode_count, device):
    _require(isinstance(initial, LugreState),
             "initial_state must be a LugreState")
    _require_tensor(torch, initial.resonators, "initial resonators", 2)
    _require_tensor(torch, initial.scalars, "initial scalars", 1)
    _require(initial.resonators.shape == (mode_count + 1, 4),
             "initial resonators must have shape (M+1, 4)")
    _require(initial.scalars.shape == (5,),
             "initial scalars must have shape 5")
    _require(initial.resonators.device == initial.scalars.device == device,
             "initial state must share the input CUDA device")


def _scalar_params(params, sample_rate):
    _require(isinstance(params, dict), "params must be a dict")
    _require(set(params) == set(_PARAM_NAMES),
             "params must contain exactly the native friction parameters")
    values = [sample_rate, *(params[name] for name in _PARAM_NAMES)]
    for value in values:
        _require(isinstance(value, Real) and not isinstance(value, bool),
                 "friction parameters and sample_rate must be real scalars")
        _require(math.isfinite(value), "parameters must be finite")
    _require(1000.0 <= sample_rate <= 1.0e7,
             "sample_rate must be in [1000, 1e7]")
    _require(params["k_static"] >= 0.0 and params["k_dynamic"] >= 0.0,
             "Coulomb coefficients must be nonnegative")
    _require(params["noisiness"] == 0.0, "only noisiness=0 is supported")
    return values


def _configured_params(values):
    """Apply native clamps, including SDT's secondary coefficient clips."""
    rate = values[0]
    raw = dict(zip(_PARAM_NAMES, values[1:]))
    ks = min(max(raw["k_static"], 0.0), 1.2)
    kd = min(max(raw["k_dynamic"], 0.0), ks)
    alpha = 1.0 - math.exp(-1.0 / (0.004 * rate))
    return [rate, alpha, max(ks, kd), min(ks, 1.0), min(kd, 1.0),
            max(raw["stribeck_vel"], 0.003),
            min(max(raw["break_away"], 0.02), 0.95),
            min(max(raw["bristle_stiffness"], 20.0), 2.5e5),
            min(max(raw["bristle_dissipation"], 0.2), 5.0e3),
            max(raw["viscosity"], 0.0)]


def _valid_values(torch, slip, normal, modes, initial):
    valid = (modes[:, :3] > 0.0).all()
    tensors = (slip, normal, modes)
    if initial is not None:
        tensors += (initial.resonators, initial.scalars)
    for value in tensors:
        valid &= torch.isfinite(value).all()
    return valid


def _mode_count(torch, modes):
    if not isinstance(modes, torch.Tensor) or modes.ndim != 2:
        return 0
    return modes.shape[0]


def _frictionless_result(torch, modes, slip, initial):
    state = LugreState(
        torch.zeros((modes.shape[0] + 1, 4), dtype=torch.float64,
                    device=modes.device),
        torch.zeros(5, dtype=torch.float64, device=modes.device))
    if initial is not None:
        state = LugreState(initial.resonators.clone(), initial.scalars.clone())
    return LugreResult(torch.zeros_like(slip), state)


def lugre_voice_device(slip_vel_m_s, normal_force_n, modes, params,
                       sample_rate, initial_state=None):
    """Render one deterministic SDT LuGre voice without host tensor reads.

    Inputs are CUDA FP64 ``[T]`` slip/normal tracks and ``[M,4]`` modal rows
    ``[frequency_hz, rt60_s, mass_kg, gain]`` with ``1 <= M <= 128``.
    ``params`` uses the native friction names and ``noisiness`` must be zero.
    The checkpoint can be passed to the next chunk. Metadata and scalar
    validation fail immediately; tensor-value validation queues CUDA
    assertions and reports failures at a later synchronization point. Inputs
    are not isolated on the caller's behalf. Noncontiguous inputs are made
    contiguous on device. Audio is ``[T]`` and validation uses no tensor
    download or host synchronization. No renderer/native-batch wiring or
    production C++ ABI is involved.
    """
    values = _scalar_params(params, sample_rate)
    torch, wp, kernels = _load_runtime()
    mode_count = _mode_count(torch, modes)
    _require(1 <= mode_count <= 128, "mode count must be in [1, 128]")
    _validate_metadata(torch, slip_vel_m_s, normal_force_n, modes,
                       initial_state, mode_count)
    valid = _valid_values(torch, slip_vel_m_s, normal_force_n, modes,
                          initial_state)
    silent = params["k_static"] == 0.0 and params["k_dynamic"] == 0.0
    if silent:
        result = _frictionless_result(torch, modes, slip_vel_m_s,
                                      initial_state)
    else:
        result = _launch(torch, wp, kernels, slip_vel_m_s, normal_force_n,
                         modes, _configured_params(values), initial_state,
                         valid)
    # Any subsequent CUDA call can surface a failed device assertion.
    torch._assert_async(valid, "LuGre tensors must be finite and frequency, "
                        "RT60 and modal mass must be positive")
    return result


def _launch(torch, wp, kernels, slip, normal, modes, params, initial, valid):
    device = modes.device
    values = [value.contiguous() for value in (slip, normal, modes)]
    resonators = torch.empty((modes.shape[0] + 1, 4), dtype=torch.float64,
                             device=device)
    scalars = torch.empty(5, dtype=torch.float64, device=device)
    audio = torch.empty_like(values[0])
    coefficients = torch.empty((modes.shape[0] + 1, 11), dtype=torch.float64,
                               device=device)
    if initial is None:
        zeros = torch.zeros((1, 4), dtype=torch.float64, device=device)
        zero_scalars = torch.zeros(1, dtype=torch.float64, device=device)
        initial_values = zeros, zero_scalars
        has_initial = False
    else:
        initial_values = (initial.resonators.contiguous(),
                          initial.scalars.contiguous())
        has_initial = True
    arrays = [wp.from_torch(value, dtype=wp.float64) for value in (
        *values, *initial_values, audio, resonators, scalars, coefficients)]
    host_parameters = torch.tensor(params, dtype=torch.float64,
                                   pin_memory=True)
    parameter_tensor = host_parameters.to(device=device, non_blocking=True)
    parameters = wp.from_torch(parameter_tensor, dtype=wp.float64)
    guard = wp.from_torch(valid.view(1), dtype=wp.bool)
    stream = wp.stream_from_torch(torch.cuda.current_stream(device))
    with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
        inputs = [*arrays[:3], parameters, *arrays[3:], has_initial,
                  guard]
        wp.launch(kernels.lugre_voice, dim=1, device=f"cuda:{device.index}",
                  inputs=inputs)
    keepalive = (host_parameters, parameter_tensor, coefficients, *values,
                 *initial_values, valid)
    for output in (audio, resonators, scalars):
        output._lugre_keepalive = keepalive
    return LugreResult(audio, LugreState(resonators, scalars))
