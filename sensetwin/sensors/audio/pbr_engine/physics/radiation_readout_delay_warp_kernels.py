"""Deterministic representative-delay FP64 modal readout for Warp."""
from __future__ import annotations

import warp as wp

MODE_BLOCK = 64


@wp.func
def _delayed_value(values: wp.array(dtype=wp.float64, ndim=2),
                   mode: int, source: wp.float64,
                   sample_count: int) -> wp.float64:
    """Linearly sample motion, returning zero before the causal origin."""
    if source < 0.0:
        return wp.float64(0.0)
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
def accumulate_mode_blocks(
    gain_real: wp.array(dtype=wp.float64, ndim=2),
    gain_imag: wp.array(dtype=wp.float64, ndim=2),
    velocity: wp.array(dtype=wp.float64, ndim=2),
    accel: wp.array(dtype=wp.float64, ndim=2),
    delay: wp.array(dtype=wp.float64, ndim=2),
    partial: wp.array(dtype=wp.float64, ndim=2),
    sample_count: int,
    mode_count: int,
    gain_stride: int,
    delay_stride: int,
):
    sample = wp.tid() % sample_count
    block = wp.tid() // sample_count
    first = block * MODE_BLOCK
    stop = wp.min(mode_count, first + MODE_BLOCK)
    total = wp.float64(0.0)
    for mode in range(first, stop):
        gain_column = _column(gain_stride, sample)
        delay_column = _column(delay_stride, sample)
        source = wp.float64(sample) - delay[mode, delay_column]
        velocity_term = gain_real[mode, gain_column]
        velocity_term *= _delayed_value(velocity, mode, source, sample_count)
        accel_term = gain_imag[mode, gain_column]
        accel_term *= _delayed_value(accel, mode, source, sample_count)
        total += velocity_term + accel_term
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
