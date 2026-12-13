"""Optional Warp acceleration for absolute-phase radiation contraction."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import numpy as np

from ..core.constants import C_AIR, PI
from .radiation_warp_batch import _gpu_accumulate_batch
from .radiation_kernel import (
    ABSOLUTE_PHASE, _phase_offset, propagation_kernel,
)

_MIN_GPU_ELEMENTS = 65_536
_RUNTIME = None
_BATCH = ContextVar("radiation_node_batch", default=None)
_SCALES = ContextVar("radiation_node_scales", default=None)


def _import_runtime():
    import torch
    if not torch.cuda.is_available():
        return None
    import warp as wp
    if wp.get_cuda_device_count() < 1:
        return None
    from . import radiation_warp_kernels as kernels
    return torch, wp, kernels


def _load_runtime():
    global _RUNTIME
    if _RUNTIME is None:
        try:
            _RUNTIME = _import_runtime() or False
        except (ImportError, RuntimeError):
            _RUNTIME = False
    return _RUNTIME or None


def _distance(values):
    out = np.asarray(values, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError("distances must have shape (samples, nodes)")
    return out


def _frequency(values):
    out = np.asarray(values, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError("frequencies must be one-dimensional")
    return out


def _weight(values, node_count):
    out = np.asarray(values, dtype=np.float64)
    if out.shape != (node_count,):
        raise ValueError("weights must have one value per node")
    return out


def _modes(values, node_count):
    out = np.asarray(values)
    if out.ndim != 2 or out.shape[1] != node_count:
        raise ValueError("modes must have shape (rows, nodes)")
    return out


def _prepare(distances, frequencies, weights, modes):
    distance = _distance(distances)
    frequency = _frequency(frequencies)
    weight = _weight(weights, distance.shape[1])
    mode = _modes(modes, distance.shape[1])
    return distance, frequency, weight, mode


def _require_shape(out, expected):
    if out.shape != expected:
        raise ValueError(f"output must have shape {expected}")


def _require_complex_out(out):
    if not np.iscomplexobj(out):
        raise ValueError("output must be complex")
    if out.ndim not in (2, 3):
        raise ValueError("output must have two or three dimensions")


def _require_frequency_modes(modes, frequency_count):
    if modes.shape[0] != frequency_count:
        raise ValueError("frequency modes need one row per frequency")


def _validate_out(out, frequency_count, sample_count, modes):
    _require_complex_out(out)
    if out.ndim == 2:
        _require_shape(out, (frequency_count, sample_count))
        _require_frequency_modes(modes, frequency_count)
        return True
    _require_shape(out, (frequency_count, sample_count, modes.shape[0]))
    return False


def _numpy_accumulate(distance, frequency, weight, modes, out,
                      frequency_modes):
    kernel = propagation_kernel(
        distance[None], frequency[:, None, None], ABSOLUTE_PHASE)
    weighted = kernel * weight[None, None, :]
    if frequency_modes:
        out += np.einsum("fn,ftn->ft", modes, weighted)
    else:
        out += np.einsum("rn,ftn->ftr", modes, weighted)


def _record(timings, backend, started, **values):
    if timings is None:
        return
    timings.clear()
    timings.update(backend=backend,
                   wall_ms=(perf_counter() - started) * 1.0e3, **values)


def _device_array(wp, device, values):
    host = np.ascontiguousarray(values, dtype=np.float64)
    return wp.array(host, dtype=wp.float64, device=device)


def _add_result(out, real, imag, frequency_modes):
    delta = real + 1j * imag
    out += delta[..., 0] if frequency_modes else delta


def _gpu_accumulate(runtime, distance, frequency, weight, modes, out,
                    frequency_modes):
    torch, wp, kernels = runtime
    device = wp.get_device(f"cuda:{torch.cuda.current_device()}")
    started = perf_counter()
    distance_wp = _device_array(wp, device, distance)
    frequency_wp = _device_array(wp, device, frequency)
    weight_wp = _device_array(wp, device, weight)
    modes_real = _device_array(wp, device, modes.real)
    modes_imag = _device_array(wp, device, modes.imag)
    sample_count = distance.shape[0]
    frequency_count = len(frequency)
    row_count = 1 if frequency_modes else modes.shape[0]
    node_count = distance.shape[1]
    block_count = (node_count + kernels.NODE_BLOCK - 1) // kernels.NODE_BLOCK
    partial_shape = (frequency_count, sample_count, row_count, block_count)
    partial_real = wp.empty(partial_shape, dtype=wp.float64, device=device)
    partial_imag = wp.empty(partial_shape, dtype=wp.float64, device=device)
    out_shape = (frequency_count, sample_count, row_count)
    out_real = wp.empty(out_shape, dtype=wp.float64, device=device)
    out_imag = wp.empty(out_shape, dtype=wp.float64, device=device)
    h2d_ms = (perf_counter() - started) * 1.0e3
    started = perf_counter()
    inputs = [distance_wp, frequency_wp, weight_wp, modes_real, modes_imag,
              partial_real, partial_imag, sample_count, row_count,
              block_count, int(frequency_modes), _phase_offset(ABSOLUTE_PHASE),
              2.0 * PI / C_AIR]
    wp.launch(kernels.accumulate_partials,
              dim=frequency_count * sample_count * row_count * block_count,
              inputs=inputs, device=device)
    wp.launch(kernels.reduce_partials,
              dim=frequency_count * sample_count * row_count,
              inputs=[partial_real, partial_imag, out_real, out_imag,
                      sample_count, row_count, block_count], device=device)
    wp.synchronize()
    kernel_ms = (perf_counter() - started) * 1.0e3
    started = perf_counter()
    real = out_real.numpy()
    imag = out_imag.numpy()
    d2h_ms = (perf_counter() - started) * 1.0e3
    _add_result(out, real, imag, frequency_modes)
    return {"h2d_ms": h2d_ms, "kernel_ms": kernel_ms, "d2h_ms": d2h_ms}



@contextmanager
def node_batch():
    """Defer node projections so an outer call can pack their transfers."""
    if _BATCH.get() is not None:
        yield
        return
    token = _BATCH.set([])
    scale_token = _SCALES.set({})
    try:
        yield
        flush_nodes()
    finally:
        _SCALES.reset(scale_token)
        _BATCH.reset(token)


def defer_scale(out, scale):
    """Apply scaling after deferred tasks write their final output array."""
    tasks = _BATCH.get()
    if tasks and any(task[5] is out for task in tasks):
        _SCALES.get()[id(out)] = scale
    else:
        out *= scale


def flush_nodes():
    """Finish deferred tasks before a host copy or derived array is made."""
    tasks = _BATCH.get()
    if not tasks:
        return
    _BATCH.set([])
    scales = _SCALES.get()
    _SCALES.set({})
    _gpu_accumulate_batch(tasks[0][0], tasks)
    _apply_scales(tasks, scales)


def _apply_scales(tasks, scales):
    for task in tasks:
        scale = scales.pop(id(task[5]), None)
        if scale is not None:
            out = task[5]
            out *= scale


def _batch_task(runtime, distance, frequency, weight, mode, out,
                frequency_modes):
    return runtime, distance, frequency, weight, mode, out, frequency_modes


def _batch_enqueue(distance, frequency, weight, mode, out, frequency_modes):
    work = _workload(distance, frequency, mode, out)
    runtime = _runtime_for(work, _MIN_GPU_ELEMENTS)
    if runtime is None:
        return False
    _BATCH.get().append(_batch_task(
        runtime, distance, frequency, weight, mode, out, frequency_modes))
    return True


def _workload(distances, frequencies, modes, out):
    rows = 1 if out.ndim == 2 else modes.shape[0]
    return len(frequencies) * len(distances) * rows * distances.shape[1]


def _limit(min_elements):
    return _MIN_GPU_ELEMENTS if min_elements is None else min_elements


def _runtime_for(work, limit):
    if work <= 0 or work < limit:
        return None
    return _load_runtime()


def gpu_worthwhile(distances, frequencies, modes, out, *, min_elements=None):
    """Report whether the optional runtime can take this whole contraction."""
    work = _workload(distances, frequencies, modes, out)
    return _runtime_for(work, _limit(min_elements)) is not None


def dispatch_nodes(distances, frequencies, weights, modes, out):
    """Run or enqueue the optional GPU stage in the active outer batch."""
    distance, frequency, weight, mode = _prepare(
        distances, frequencies, weights, modes)
    frequency_modes = _validate_out(
        out, len(frequency), len(distance), mode)
    if _BATCH.get() is not None:
        return _batch_enqueue(
            distance, frequency, weight, mode, out, frequency_modes)
    if not gpu_worthwhile(distance, frequency, mode, out):
        return False
    accumulate_nodes(distance, frequency, weight, mode, out, min_elements=0)
    return True


def accumulate_nodes(distances, frequencies, weights, modes, out, *,
                     min_elements=None, timings=None):
    """Add one absolute-phase node contraction to a complex NumPy output."""
    started = perf_counter()
    distance, frequency, weight, mode = _prepare(
        distances, frequencies, weights, modes)
    frequency_modes = _validate_out(
        out, len(frequency), len(distance), mode)
    work = _workload(distance, frequency, mode, out)
    runtime = _runtime_for(work, _limit(min_elements))
    if runtime is None:
        _numpy_accumulate(distance, frequency, weight, mode, out,
                          frequency_modes)
        _record(timings, "numpy", started)
        return
    metrics = _gpu_accumulate(runtime, distance, frequency, weight, mode, out,
                              frequency_modes)
    _record(timings, "warp", started, **metrics)
