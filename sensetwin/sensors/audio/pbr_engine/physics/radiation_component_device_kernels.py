"""Fused 64-node component contraction with representative-delay outputs."""
from __future__ import annotations

import warp as wp

from .radiation_warp_kernels import NODE_BLOCK, _complex_product


@wp.kernel
def accumulate_component_partials(
    distances: wp.array(dtype=wp.float64, ndim=2),
    frequencies: wp.array(dtype=wp.float64, ndim=1),
    weights: wp.array(dtype=wp.float64, ndim=1),
    modes_real: wp.array(dtype=wp.float64, ndim=2),
    modes_imag: wp.array(dtype=wp.float64, ndim=2),
    coefficient_real: wp.array(dtype=wp.float64, ndim=2),
    coefficient_imag: wp.array(dtype=wp.float64, ndim=2),
    partial_real: wp.array(dtype=wp.float64, ndim=3),
    partial_imag: wp.array(dtype=wp.float64, ndim=3),
    sample_count: int,
    mode_count: int,
    block_count: int,
    offset: wp.float64,
    wave_scale: wp.float64,
):
    index = wp.tid()
    block = index % block_count
    mode = (index // block_count) % mode_count
    sample = index // (block_count * mode_count)
    start = block * NODE_BLOCK
    stop = wp.min(distances.shape[0], start + NODE_BLOCK)
    total_real = wp.float64(0.0)
    total_imag = wp.float64(0.0)
    for frequency in range(frequencies.shape[0]):
        wave = wave_scale * frequencies[frequency]
        for node in range(start, stop):
            distance = distances[node, sample]
            phase = wave * (distance - offset)
            kernel_real = wp.cos(phase) / distance
            kernel_imag = -wp.sin(phase) / distance
            term_real, term_imag = _complex_product(
                kernel_real, kernel_imag,
                coefficient_real[frequency, mode],
                coefficient_imag[frequency, mode])
            term_real, term_imag = _complex_product(
                term_real, term_imag, modes_real[mode, node],
                modes_imag[mode, node])
            total_real += weights[node] * term_real
            total_imag += weights[node] * term_imag
    partial_real[mode, sample, block] = total_real
    partial_imag[mode, sample, block] = total_imag


@wp.kernel
def reduce_component_partials(
    partial_real: wp.array(dtype=wp.float64, ndim=3),
    partial_imag: wp.array(dtype=wp.float64, ndim=3),
    scale: wp.array(dtype=wp.float64, ndim=1),
    out_real: wp.array(dtype=wp.float64, ndim=2),
    out_imag: wp.array(dtype=wp.float64, ndim=2),
    mode_count: int,
    block_count: int,
):
    index = wp.tid()
    mode = index % mode_count
    sample = index // mode_count
    total_real = wp.float64(0.0)
    total_imag = wp.float64(0.0)
    for block in range(block_count):
        total_real += partial_real[mode, sample, block]
        total_imag += partial_imag[mode, sample, block]
    out_real[mode, sample] = total_real * scale[mode]
    out_imag[mode, sample] = total_imag * scale[mode]
