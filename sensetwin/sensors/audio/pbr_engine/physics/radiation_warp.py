"""CUDA Warp acceleration for absolute-phase radiation contraction."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import numpy as np

from ..core.constants import C_AIR, PI
from .radiation_kernel import (
    ABSOLUTE_PHASE, _phase_offset, propagation_kernel,
)
from .radiation_track_routing import (
    apply_finalizers, apply_scales as _apply_scales, begin_finalizers,
    defer_scatter,
    defer_or_apply_scale, reset_finalizers, take_finalizers,
)
_MIN_GPU_ELEMENTS = 65_536
_RUNTIME = None
_BATCH = ContextVar("radiation_node_batch", default=None)
_SCALES = ContextVar("radiation_node_scales", default=None)


def _import_runtime():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    import warp as wp
    if wp.get_cuda_device_count() < 1:
        raise RuntimeError("Warp reports no CUDA devices")
    from . import radiation_warp_kernels as kernels
    return torch, wp, kernels


def _load_runtime():
    """Load the required CUDA runtime without caching unavailable states."""
    global _RUNTIME
    if _RUNTIME is None:
        try:
            _RUNTIME = _import_runtime()
        except (ImportError, OSError, RuntimeError) as error:
            raise RuntimeError(
                "radiation contraction backend=warp device=cuda "
                f"unavailable; reason={error!r}") from error
    return _RUNTIME


def _array(values, name, ndim, dtype=None):
    out = np.asarray(values, dtype=dtype)
    if out.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    return out


def _prepare(distances, frequencies, weights, modes):
    distance = _array(distances, "distances", 2, np.float64)
    frequency = _array(frequencies, "frequencies", 1, np.float64)
    weight = _array(weights, "weights", 1, np.float64)
    mode = _array(modes, "modes", 2)
    if weight.shape != (distance.shape[1],):
        raise ValueError("weights must have one value per node")
    if mode.shape[1] != distance.shape[1]:
        raise ValueError("modes must have shape (rows, nodes)")
    return distance, frequency, weight, mode


def _validate_out(out, frequency_count, sample_count, modes):
    if not np.iscomplexobj(out):
        raise ValueError("output must be complex")
    if out.ndim == 2:
        expected = (frequency_count, sample_count)
        if modes.shape[0] != frequency_count:
            raise ValueError("frequency modes need one row per frequency")
        if out.shape != expected:
            raise ValueError(f"output must have shape {expected}")
        return True
    if out.ndim != 3:
        raise ValueError("output must have two or three dimensions")
    expected = (frequency_count, sample_count, modes.shape[0])
    if out.shape != expected:
        raise ValueError(f"output must have shape {expected}")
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
    finalizer_token = begin_finalizers()
    try:
        yield
        flush_nodes()
    finally:
        reset_finalizers(finalizer_token)
        _SCALES.reset(scale_token)
        _BATCH.reset(token)


def defer_scale(out, scale):
    """Apply scaling after deferred tasks write their final output array."""
    defer_or_apply_scale(out, scale, _BATCH.get(), _SCALES.get())


def flush_nodes():
    """Finish deferred tasks before a host copy or derived array is made."""
    tasks = _BATCH.get()
    if not tasks:
        return
    from .radiation_batch import execute_window

    _BATCH.set([])
    scales = _SCALES.get()
    _SCALES.set({})
    finalizers = take_finalizers()
    window = _node_window(tasks)
    execute_window(window, backend="warp")
    _apply_scales(tasks, scales)
    apply_finalizers(finalizers)


def _node_window(tasks):
    return [dict(distances=task[1], frequencies=task[2],
                 weights=task[3], modes=task[4], output=task[5],
                 mode_kind="frequency" if task[6] else "shared")
            for task in tasks]


def _batch_enqueue(distance, frequency, weight, mode, out, frequency_modes):
    work = _workload(distance, frequency, mode, out)
    runtime = _runtime_for(work, _MIN_GPU_ELEMENTS)
    if runtime is None:
        return False
    _BATCH.get().append((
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
    try:
        runtime = _load_runtime()
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(
            "radiation contraction backend=warp device=cuda "
            f"unavailable; reason={error!r}") from error
    if runtime is None:
        raise RuntimeError(
            "radiation contraction backend=warp device=cuda "
            "unavailable; reason=runtime loader returned no runtime")
    return runtime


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
                      min_elements=None, timings=None, backend="auto"):
    """Add one absolute-phase contraction to a complex NumPy output.

    Auto requires Warp CUDA for eligible work. Small/empty work retains the
    inexpensive NumPy path; ``backend='numpy'`` explicitly selects it.
    """
    if backend not in ("auto", "warp", "numpy"):
        raise ValueError("backend must be 'auto', 'warp' or 'numpy'")
    started = perf_counter()
    distance, frequency, weight, mode = _prepare(
        distances, frequencies, weights, modes)
    frequency_modes = _validate_out(
        out, len(frequency), len(distance), mode)
    work = _workload(distance, frequency, mode, out)
    if backend == "numpy":
        _numpy_accumulate(distance, frequency, weight, mode, out,
                          frequency_modes)
        _record(timings, "numpy", started)
        return
    runtime = _runtime_for(work, _limit(min_elements))
    if runtime is None:
        _numpy_accumulate(distance, frequency, weight, mode, out,
                          frequency_modes)
        _record(timings, "numpy", started)
        return
    try:
        metrics = _gpu_accumulate(
            runtime, distance, frequency, weight, mode, out, frequency_modes)
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(
            "radiation contraction backend=warp device=cuda "
            f"failed; reason={error!r}") from error
    _record(timings, "warp", started, **metrics)
