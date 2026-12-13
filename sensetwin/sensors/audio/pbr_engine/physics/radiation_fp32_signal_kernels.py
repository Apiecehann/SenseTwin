"""Experimental FP32 radiation projection and modal readout kernels."""
from __future__ import annotations

import warp as wp

NODE_BLOCK = 64
MODE_BLOCK = 64


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def accumulate_node_partials(
    distances: wp.array(dtype=wp.float32, ndim=2),
    frequencies: wp.array(dtype=wp.float32, ndim=1),
    weights: wp.array(dtype=wp.float32, ndim=1),
    modes_real: wp.array(dtype=wp.float32, ndim=2),
    modes_imag: wp.array(dtype=wp.float32, ndim=2),
    partial_real: wp.array(dtype=wp.float32, ndim=4),
    partial_imag: wp.array(dtype=wp.float32, ndim=4),
    sample_count: int,
    row_count: int,
    block_count: int,
    offset: wp.float32,
    wave_scale: wp.float32,
):
    index = wp.tid()
    block = index % block_count
    row = (index // block_count) % row_count
    sample = (index // (block_count * row_count)) % sample_count
    frequency = index // (block_count * row_count * sample_count)
    start = block * NODE_BLOCK
    stop = wp.min(distances.shape[1], start + NODE_BLOCK)
    wave = wave_scale * frequencies[frequency]
    total_real = wp.float32(0.0)
    total_imag = wp.float32(0.0)
    for node in range(start, stop):
        distance = distances[sample, node]
        phase = wave * (distance - offset)
        kernel_real = wp.cos(phase) / distance
        kernel_imag = -wp.sin(phase) / distance
        mode_real = modes_real[row, node]
        mode_imag = modes_imag[row, node]
        term_real = kernel_real * mode_real - kernel_imag * mode_imag
        term_imag = kernel_real * mode_imag + kernel_imag * mode_real
        total_real += weights[node] * term_real
        total_imag += weights[node] * term_imag
    partial_real[frequency, sample, row, block] = total_real
    partial_imag[frequency, sample, row, block] = total_imag


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def reduce_node_partials(
    partial_real: wp.array(dtype=wp.float32, ndim=4),
    partial_imag: wp.array(dtype=wp.float32, ndim=4),
    out_real: wp.array(dtype=wp.float32, ndim=3),
    out_imag: wp.array(dtype=wp.float32, ndim=3),
    sample_count: int,
    row_count: int,
    block_count: int,
):
    index = wp.tid()
    row = index % row_count
    sample = (index // row_count) % sample_count
    frequency = index // (row_count * sample_count)
    total_real = wp.float32(0.0)
    total_imag = wp.float32(0.0)
    for block in range(block_count):
        total_real += partial_real[frequency, sample, row, block]
        total_imag += partial_imag[frequency, sample, row, block]
    out_real[frequency, sample, row] = total_real
    out_imag[frequency, sample, row] = total_imag


@wp.func
def _delayed(values: wp.array(dtype=wp.float32, ndim=2),
             mode: int, source: wp.float32, sample_count: int) -> wp.float32:
    if source < 0.0:
        return wp.float32(0.0)
    lower = wp.floor(source)
    fraction = source - lower
    left = wp.int(lower)
    right = wp.min(left + 1, sample_count - 1)
    first = values[mode, left]
    second = values[mode, right]
    return first + fraction * (second - first)


@wp.func
def _column(width: int, sample: int) -> int:
    return 0 if width == 1 else sample


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def accumulate_mode_partials(
    gain_real: wp.array(dtype=wp.float32, ndim=2),
    gain_imag: wp.array(dtype=wp.float32, ndim=2),
    velocity: wp.array(dtype=wp.float32, ndim=2),
    accel: wp.array(dtype=wp.float32, ndim=2),
    delay: wp.array(dtype=wp.float32, ndim=2),
    partial: wp.array(dtype=wp.float32, ndim=2),
    sample_count: int,
    mode_count: int,
    gain_stride: int,
    delay_stride: int,
):
    sample = wp.tid() % sample_count
    block = wp.tid() // sample_count
    first = block * MODE_BLOCK
    stop = wp.min(mode_count, first + MODE_BLOCK)
    total = wp.float32(0.0)
    for mode in range(first, stop):
        gain_column = _column(gain_stride, sample)
        delay_column = _column(delay_stride, sample)
        source = wp.float32(sample) - delay[mode, delay_column]
        velocity_term = gain_real[mode, gain_column]
        velocity_term *= _delayed(velocity, mode, source, sample_count)
        accel_term = gain_imag[mode, gain_column]
        accel_term *= _delayed(accel, mode, source, sample_count)
        total += velocity_term + accel_term
    partial[block, sample] = total


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def reduce_mode_partials(
    partial: wp.array(dtype=wp.float32, ndim=2),
    out: wp.array(dtype=wp.float32, ndim=1),
    block_count: int,
):
    sample = wp.tid()
    total = wp.float32(0.0)
    for block in range(block_count):
        total += partial[block, sample]
    out[sample] = total
