"""Three-stage FP64 kernels for flattened ragged radiation windows."""
from __future__ import annotations

import warp as wp

from ..core.constants import C_AIR, PI
from .radiation_moving_geometry_device_kernels import (
    _pose, _rotate_inverse, _solve, _valid_solution,
)
from .radiation_warp_kernels import NODE_BLOCK

# Columns: nodes, samples, frequencies, rows, blocks, frequency_modes,
# distance, frequency, node, mode, point, receiver, time, track, geometry,
# track length. Kinds: direct, static, moving.
_NODE, _SAMPLE, _FREQUENCY, _ROW, _BLOCK = range(5)
_FREQUENCY_MODES, _DISTANCE, _FREQUENCY_OFFSET = range(5, 8)
_NODE_OFFSET, _MODE, _POINT, _RECEIVER, _TIME, _TRACK = range(8, 14)
_GEOMETRY, _TRACK_COUNT, _MODE_IMAG = 14, 15, 16
_DIRECT, _STATIC, _MOVING = 0, 1, 2
_NAN = float("nan")


@wp.func
def _upper_bound(offsets: wp.array(dtype=wp.int32, ndim=1),
                 index: int) -> int:
    low = int(0)
    high = int(offsets.shape[0] - 2)
    while low < high:
        middle = (low + high + 1) // 2
        if offsets[middle] <= index:
            low = middle
        else:
            high = middle - 1
    return low


@wp.func
def _static_value(point: wp.vec3d, receiver: wp.vec3d,
                  minimum: wp.float64) -> wp.float64:
    delta = point - receiver
    squared = wp.dot(delta, delta)
    if squared <= 0.0 or not wp.isfinite(squared):
        return wp.float64(_NAN)
    return wp.max(wp.sqrt(squared), minimum)


@wp.func
def _moving_value(tracks: wp.array(dtype=wp.float64, ndim=2),
                  first: int, count: int, now: wp.float64,
                  point: wp.vec3d, receiver: wp.vec3d,
                  sample_rate: wp.float64, minimum: wp.float64,
                  ratio: wp.float64) -> wp.float64:
    view = tracks[first:first + count]
    px, py, pz, quaternion = _pose(view, now * sample_rate)
    offset = _rotate_inverse(receiver - wp.vec3d(px, py, pz), quaternion)
    current = wp.sqrt(wp.dot(offset - point, offset - point))
    if current <= 0.0 or not wp.isfinite(current):
        return wp.float64(_NAN)
    value, retarded, pending = _solve(
        view, point, receiver, sample_rate, now,
        wp.max(current, minimum), ratio, minimum)
    if not _valid_solution(now, retarded, value, pending):
        return wp.float64(_NAN)
    return value


@wp.func
def _distance_value(values: wp.array(dtype=wp.float64, ndim=1),
                    distances: wp.array(dtype=wp.float64, ndim=1),
                    task_meta: wp.array(dtype=wp.int32, ndim=2),
                    task: int, index: int) -> wp.float64:
    if task_meta[task, _GEOMETRY] == _DIRECT:
        return values[index]
    return distances[index]


@wp.kernel
def prepare_geometry(
    points: wp.array(dtype=wp.float64, ndim=1),
    receivers: wp.array(dtype=wp.float64, ndim=1),
    times: wp.array(dtype=wp.float64, ndim=1),
    tracks: wp.array(dtype=wp.float64, ndim=2),
    distances: wp.array(dtype=wp.float64, ndim=1),
    task_meta: wp.array(dtype=wp.int32, ndim=2),
    geometry_offsets: wp.array(dtype=wp.int32, ndim=1),
    scalars: wp.array(dtype=wp.float64, ndim=1),
):
    item = wp.tid()
    task = _upper_bound(geometry_offsets, item)
    local = item - geometry_offsets[task]
    node = local % task_meta[task, _NODE]
    sample = local // task_meta[task, _NODE]
    target = task_meta[task, _DISTANCE] + local
    kind = task_meta[task, _GEOMETRY]
    if kind == _DIRECT:
        return
    point_index = task_meta[task, _POINT] + node * 3
    receiver_index = task_meta[task, _RECEIVER] + sample * 3
    point = wp.vec3d(points[point_index], points[point_index + 1],
                     points[point_index + 2])
    receiver = wp.vec3d(
        receivers[receiver_index], receivers[receiver_index + 1],
        receivers[receiver_index + 2])
    now = times[task_meta[task, _TIME] + sample]
    minimum = scalars[task * 3 + 1]
    if kind == _STATIC:
        distances[target] = _static_value(point, receiver, minimum)
        return
    distances[target] = _moving_value(
        tracks, task_meta[task, _TRACK], task_meta[task, _TRACK_COUNT],
        now, point, receiver, scalars[task * 3], minimum,
        scalars[task * 3 + 2])


@wp.kernel
def accumulate_partials(
    values: wp.array(dtype=wp.float64, ndim=1),
    distances: wp.array(dtype=wp.float64, ndim=1),
    frequencies: wp.array(dtype=wp.float64, ndim=1),
    weights: wp.array(dtype=wp.float64, ndim=1),
    modes_real: wp.array(dtype=wp.float64, ndim=1),
    modes_imag: wp.array(dtype=wp.float64, ndim=1),
    partial_real: wp.array(dtype=wp.float64, ndim=1),
    partial_imag: wp.array(dtype=wp.float64, ndim=1),
    task_meta: wp.array(dtype=wp.int32, ndim=2),
    block_offsets: wp.array(dtype=wp.int32, ndim=1),
    partial_offsets: wp.array(dtype=wp.int32, ndim=1),
    wave_scale: wp.float64,
):
    item = wp.tid()
    task = _upper_bound(block_offsets, item)
    local = item - block_offsets[task]
    blocks = task_meta[task, _BLOCK]
    sample = local // blocks
    block = local % blocks
    nodes = task_meta[task, _NODE]
    samples = task_meta[task, _SAMPLE]
    frequencies_count = task_meta[task, _FREQUENCY]
    rows = task_meta[task, _ROW]
    frequency_modes = task_meta[task, _FREQUENCY_MODES] != 0
    start = block * NODE_BLOCK
    stop = wp.min(nodes, start + NODE_BLOCK)
    distance_offset = task_meta[task, _DISTANCE]
    node_offset = task_meta[task, _NODE_OFFSET]
    mode_offset = task_meta[task, _MODE]
    frequency_offset = task_meta[task, _FREQUENCY_OFFSET]
    partial_offset = partial_offsets[task]
    for frequency in range(frequencies_count):
        wave = wave_scale * frequencies[frequency_offset + frequency]
        base = partial_offset + (
            (frequency * samples + sample) * rows) * blocks + block
        for row in range(rows):
            partial_real[base + row * blocks] = wp.float64(0.0)
            partial_imag[base + row * blocks] = wp.float64(0.0)
        for node in range(start, stop):
            distance_index = distance_offset + sample * nodes + node
            distance = _distance_value(
                values, distances, task_meta, task, distance_index)
            phase = wave * distance
            kernel_real = wp.cos(phase) / distance
            kernel_imag = -wp.sin(phase) / distance
            weight = weights[node_offset + node]
            for row in range(rows):
                mode_row = frequency if frequency_modes else row
                index = mode_offset + mode_row * nodes + node
                mode_real = modes_real[index]
                imag_index = index - task_meta[task, _MODE]
                imag_index += task_meta[task, _MODE_IMAG]
                mode_imag = modes_imag[imag_index]
                term_real = kernel_real * mode_real - kernel_imag * mode_imag
                term_imag = kernel_real * mode_imag + kernel_imag * mode_real
                target = base + row * blocks
                partial_real[target] = (
                    partial_real[target] + weight * term_real)
                partial_imag[target] = (
                    partial_imag[target] + weight * term_imag)


@wp.kernel
def reduce_partials(
    partial_real: wp.array(dtype=wp.float64, ndim=1),
    partial_imag: wp.array(dtype=wp.float64, ndim=1),
    out_real: wp.array(dtype=wp.float64, ndim=1),
    out_imag: wp.array(dtype=wp.float64, ndim=1),
    task_meta: wp.array(dtype=wp.int32, ndim=2),
    output_offsets: wp.array(dtype=wp.int32, ndim=1),
    partial_offsets: wp.array(dtype=wp.int32, ndim=1),
):
    item = wp.tid()
    task = _upper_bound(output_offsets, item)
    local = item - output_offsets[task]
    rows = task_meta[task, _ROW]
    samples = task_meta[task, _SAMPLE]
    row = local % rows
    sample = (local // rows) % samples
    frequency = local // (rows * samples)
    blocks = task_meta[task, _BLOCK]
    partial = partial_offsets[task] + (
        (frequency * samples + sample) * rows + row) * blocks
    total_real = wp.float64(0.0)
    total_imag = wp.float64(0.0)
    for block in range(blocks):
        total_real += partial_real[partial + block]
        total_imag += partial_imag[partial + block]
    out_real[item] = total_real
    out_imag[item] = total_imag
