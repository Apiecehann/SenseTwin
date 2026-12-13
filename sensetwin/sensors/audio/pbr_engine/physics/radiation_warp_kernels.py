"""Deterministic real/imaginary kernels for radiation node contraction."""
from __future__ import annotations

import warp as wp

NODE_BLOCK = 64


@wp.func
def _complex_product(ar: wp.float64, ai: wp.float64,
                     br: wp.float64, bi: wp.float64):
    return ar * br - ai * bi, ar * bi + ai * br


@wp.kernel
def accumulate_partials(
    distances: wp.array(dtype=wp.float64, ndim=2),
    frequencies: wp.array(dtype=wp.float64, ndim=1),
    weights: wp.array(dtype=wp.float64, ndim=1),
    modes_real: wp.array(dtype=wp.float64, ndim=2),
    modes_imag: wp.array(dtype=wp.float64, ndim=2),
    partial_real: wp.array(dtype=wp.float64, ndim=4),
    partial_imag: wp.array(dtype=wp.float64, ndim=4),
    sample_count: int,
    row_count: int,
    block_count: int,
    frequency_modes: int,
    offset: wp.float64,
    wave_scale: wp.float64,
):
    index = wp.tid()
    block = index % block_count
    row = (index // block_count) % row_count
    sample = (index // (block_count * row_count)) % sample_count
    frequency = index // (block_count * row_count * sample_count)
    mode_row = frequency if frequency_modes != 0 else row
    start = block * NODE_BLOCK
    stop = wp.min(distances.shape[1], start + NODE_BLOCK)
    wave = wave_scale * frequencies[frequency]
    total_real = wp.float64(0.0)
    total_imag = wp.float64(0.0)
    for node in range(start, stop):
        distance = distances[sample, node]
        phase = wave * (distance - offset)
        kernel_real = wp.cos(phase) / distance
        kernel_imag = -wp.sin(phase) / distance
        term_real, term_imag = _complex_product(
            kernel_real, kernel_imag,
            modes_real[mode_row, node], modes_imag[mode_row, node])
        total_real += weights[node] * term_real
        total_imag += weights[node] * term_imag
    partial_real[frequency, sample, row, block] = total_real
    partial_imag[frequency, sample, row, block] = total_imag


@wp.kernel
def reduce_partials(
    partial_real: wp.array(dtype=wp.float64, ndim=4),
    partial_imag: wp.array(dtype=wp.float64, ndim=4),
    out_real: wp.array(dtype=wp.float64, ndim=3),
    out_imag: wp.array(dtype=wp.float64, ndim=3),
    sample_count: int,
    row_count: int,
    block_count: int,
):
    index = wp.tid()
    row = index % row_count
    sample = (index // row_count) % sample_count
    frequency = index // (row_count * sample_count)
    total_real = wp.float64(0.0)
    total_imag = wp.float64(0.0)
    for block in range(block_count):
        total_real += partial_real[frequency, sample, row, block]
        total_imag += partial_imag[frequency, sample, row, block]
    out_real[frequency, sample, row] = total_real
    out_imag[frequency, sample, row] = total_imag
