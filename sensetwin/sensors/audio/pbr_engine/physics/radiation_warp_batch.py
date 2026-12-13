"""Packed private-partial execution for deferred Warp node projections."""
from __future__ import annotations

from time import perf_counter

import numpy as np

from ..core.constants import C_AIR, PI
from .radiation_kernel import ABSOLUTE_PHASE, _phase_offset
from .radiation_budget import Budget, fp64_bytes, require_batch


def _task_arrays(wp, task, offsets, packed, device):
    distance, frequency, weight, mode = task[1:5]
    values = (distance, frequency, weight, mode.real, mode.imag)
    arrays = []
    for value, shape in zip(values, (distance.shape, frequency.shape,
                                     weight.shape, mode.shape, mode.shape)):
        first = offsets[0]
        last = first + value.size
        arrays.append(wp.from_torch(
            packed[first:last].view(shape), dtype=wp.float64))
        offsets[0] = last
    return arrays


def _task_shapes(task):
    frequency, sample_count = len(task[2]), len(task[1])
    rows = 1 if task[6] else task[4].shape[0]
    blocks = (task[1].shape[1] + 63) // 64
    return (frequency, sample_count, rows, blocks), (
        frequency, sample_count, rows)


def _task_buffers(wp, task, device):
    partial, out_shape = _task_shapes(task)
    return {
        "partial_real": wp.empty(partial, dtype=wp.float64, device=device),
        "partial_imag": wp.empty(partial, dtype=wp.float64, device=device),
        "out_shape": out_shape,
    }


def _launch_task(wp, kernels, task, arrays, buffers, device):
    sample_count, node_count = task[1].shape
    frequency_count = len(task[2])
    rows = buffers["out_shape"][2]
    blocks = (node_count + 63) // 64
    wp.launch(
        kernels.accumulate_partials,
        dim=frequency_count * sample_count * rows * blocks,
        inputs=arrays + [buffers["partial_real"], buffers["partial_imag"],
                         sample_count, rows, blocks, int(task[6]),
                         _phase_offset(ABSOLUTE_PHASE), 2.0 * PI / C_AIR],
        device=device)
    wp.launch(
        kernels.reduce_partials, dim=frequency_count * sample_count * rows,
        inputs=[buffers["partial_real"], buffers["partial_imag"],
                buffers["out_real"], buffers["out_imag"], sample_count, rows,
                blocks], device=device)


def _preflight(tasks):
    estimates = []
    for task in tasks:
        partial, out_shape = _task_shapes(task)
        estimates.append(Budget(device=2 * fp64_bytes(partial, out_shape)))
    require_batch(estimates)


def _pack(torch, tasks):
    started = perf_counter()
    payload = np.ascontiguousarray(np.concatenate([
        np.ascontiguousarray(value, dtype=np.float64).reshape(-1)
        for task in tasks for value in (
            task[1], task[2], task[3], task[4].real, task[4].imag)]))
    Budget(host=payload.nbytes, device=payload.nbytes).checked()
    packed = torch.as_tensor(payload, dtype=torch.float64, device="cuda")
    total = 2 * sum(int(np.prod(_task_shapes(task)[1])) for task in tasks)
    output = torch.empty(total, dtype=torch.float64, device="cuda")
    return packed, output, (perf_counter() - started) * 1.0e3


def _launch_all(wp, kernels, tasks, packed, output, device):
    started = perf_counter()
    offsets = [0]
    cursor = 0
    for task in tasks:
        arrays = _task_arrays(wp, task, offsets, packed, device)
        buffers = _task_buffers(wp, task, device)
        count = int(np.prod(buffers["out_shape"]))
        buffers["out_real"] = wp.from_torch(
            output[cursor:cursor + count].view(buffers["out_shape"]))
        buffers["out_imag"] = wp.from_torch(
            output[cursor + count:cursor + 2 * count].view(
                buffers["out_shape"]))
        cursor += 2 * count
        _launch_task(wp, kernels, task, arrays, buffers, device)
    wp.synchronize()
    return (perf_counter() - started) * 1.0e3


def _add_all(tasks, values):
    from .radiation_warp import _add_result

    cursor = 0
    for task in tasks:
        shape = _task_shapes(task)[1]
        count = int(np.prod(shape))
        real = values[cursor:cursor + count].reshape(shape)
        imag = values[cursor + count:cursor + 2 * count].reshape(shape)
        _add_result(task[5], real, imag, task[6])
        cursor += 2 * count


def _gpu_accumulate_batch(runtime, tasks):
    from .radiation_warp import _gpu_accumulate

    if len(tasks) == 1:
        task = tasks[0]
        return [_gpu_accumulate(runtime, *task[1:])]
    torch, wp, kernels = runtime
    device = wp.get_device(f"cuda:{torch.cuda.current_device()}")
    _preflight(tasks)
    packed, output, h2d_ms = _pack(torch, tasks)
    kernel_ms = _launch_all(wp, kernels, tasks, packed, output, device)
    started = perf_counter()
    values = output.cpu().numpy()
    d2h_ms = (perf_counter() - started) * 1.0e3
    _add_all(tasks, values)
    return [{"h2d_ms": h2d_ms, "kernel_ms": kernel_ms,
             "d2h_ms": d2h_ms} for _ in tasks]
