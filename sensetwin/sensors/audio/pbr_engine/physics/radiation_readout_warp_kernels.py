"""Deterministic two-stage FP64 fused modal readout kernels for Warp."""
from __future__ import annotations

import warp as wp

MODE_BLOCK = 64


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def accumulate_mode_blocks(
    gain_real: wp.array(dtype=wp.float64, ndim=2),
    gain_imag: wp.array(dtype=wp.float64, ndim=2),
    velocity: wp.array(dtype=wp.float64, ndim=2),
    accel: wp.array(dtype=wp.float64, ndim=2),
    partial: wp.array(dtype=wp.float64, ndim=2),
    sample_count: int,
    mode_count: int,
    gain_stride: int,
):
    sample = wp.tid() % sample_count
    block = wp.tid() // sample_count
    first = block * MODE_BLOCK
    stop = wp.min(mode_count, first + MODE_BLOCK)
    total = wp.float64(0.0)
    for mode in range(first, stop):
        column = 0 if gain_stride == 1 else sample
        term = gain_real[mode, column] * velocity[mode, sample]
        term += gain_imag[mode, column] * accel[mode, sample]
        total += term
    partial[block, sample] = total


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def reduce_mode_blocks(
    partial: wp.array(dtype=wp.float64, ndim=2),
    out: wp.array(dtype=wp.float64, ndim=1),
    block_count: int,
):
    sample = wp.tid()
    total = wp.float64(0.0)
    for block in range(block_count):
        total += partial[block, sample]
    out[sample] = total
