"""Contiguous pinned CUDA staging for acoustic pair summary drains."""
from __future__ import annotations

import warp as wp


@wp.func
def _pair_hash(world: int, shape0: int, shape1: int):
    value = world * 73856093 ^ shape0 * 19349663 ^ shape1 * 83492791
    return value & 2147483647


@wp.func
def _slot_state(states: wp.array(dtype=wp.int32), slot: int):
    state = wp.atomic_cas(states, slot, 1, 1)
    while state == 1:
        state = wp.atomic_cas(states, slot, 1, 1)
    return state


@wp.func
def _insert_slot(
    slot: int, world: int, shape0: int, shape1: int,
    states: wp.array(dtype=wp.int32),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
):
    out_world[slot] = world
    out_shape0[slot] = shape0
    out_shape1[slot] = shape1
    wp.atomic_exch(states, slot, 2)
    return slot


@wp.func
def _same_pair(
    slot: int, world: int, shape0: int, shape1: int,
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
):
    return (out_world[slot] == world and out_shape0[slot] == shape0
            and out_shape1[slot] == shape1)


@wp.func
def _matching_slot(
    slot: int, state: int, world: int, shape0: int, shape1: int,
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
):
    if state != 2:
        return -1
    if _same_pair(slot, world, shape0, shape1,
                  out_world, out_shape0, out_shape1):
        return slot
    return -1


@wp.func
def _claim_slot(
    slot: int, world: int, shape0: int, shape1: int,
    states: wp.array(dtype=wp.int32),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
):
    previous = wp.atomic_cas(states, slot, 0, 1)
    if previous == 0:
        return _insert_slot(
            slot, world, shape0, shape1, states,
            out_world, out_shape0, out_shape1)
    return -1


@wp.func
def _probe_slot(
    slot: int, world: int, shape0: int, shape1: int,
    states: wp.array(dtype=wp.int32),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
):
    state = _slot_state(states, slot)
    if state == 0:
        claimed = _claim_slot(
            slot, world, shape0, shape1, states,
            out_world, out_shape0, out_shape1)
        if claimed >= 0:
            return claimed
        state = _slot_state(states, slot)
    return _matching_slot(
        slot, state, world, shape0, shape1,
        out_world, out_shape0, out_shape1)


@wp.func
def _find_or_insert(
    world: int, shape0: int, shape1: int, capacity: int,
    states: wp.array(dtype=wp.int32),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
):
    start = _pair_hash(world, shape0, shape1) % capacity
    for probe in range(capacity):
        slot = (start + probe) % capacity
        found = _probe_slot(
            slot, world, shape0, shape1, states,
            out_world, out_shape0, out_shape1)
        if found >= 0:
            return found
    return -1


@wp.kernel(enable_backward=False)
def pack_pair_summary(
    substep_count: wp.array(dtype=wp.int32),
    capture_sequence: wp.array(dtype=wp.int32),
    duration_s: wp.array(dtype=wp.float32),
    overflowed: wp.array(dtype=wp.int32),
    dropped_rows: wp.array(dtype=wp.int32),
    world: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    first_occupied: wp.array(dtype=wp.int32),
    last_occupied: wp.array(dtype=wp.int32),
    occupied: wp.array(dtype=wp.int32),
    longest_absent: wp.array(dtype=wp.int32),
    normal_impulse: wp.array(dtype=wp.float32),
    tangent_impulse: wp.array(dtype=wp.vec3),
    work: wp.array(dtype=wp.float32),
    slip: wp.array(dtype=wp.float32),
    closing: wp.array(dtype=wp.float32),
    midpoint: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    out_substep_count: wp.array(dtype=wp.int32),
    out_capture_sequence: wp.array(dtype=wp.int32),
    out_duration_s: wp.array(dtype=wp.float32),
    out_overflowed: wp.array(dtype=wp.int32),
    out_dropped_rows: wp.array(dtype=wp.int32),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
    out_first_occupied: wp.array(dtype=wp.int32),
    out_last_occupied: wp.array(dtype=wp.int32),
    out_occupied: wp.array(dtype=wp.int32),
    out_longest_absent: wp.array(dtype=wp.int32),
    out_normal_impulse: wp.array(dtype=wp.float32),
    out_tangent_impulse: wp.array(dtype=wp.vec3),
    out_work: wp.array(dtype=wp.float32),
    out_slip: wp.array(dtype=wp.float32),
    out_closing: wp.array(dtype=wp.float32),
    out_midpoint: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    if i == 0:
        out_substep_count[0] = substep_count[0]
        out_capture_sequence[0] = capture_sequence[0]
        out_duration_s[0] = duration_s[0]
        out_overflowed[0] = overflowed[0]
        out_dropped_rows[0] = dropped_rows[0]
    out_world[i] = world[i]
    out_shape0[i] = shape0[i]
    out_shape1[i] = shape1[i]
    out_first_occupied[i] = first_occupied[i]
    out_last_occupied[i] = last_occupied[i]
    out_occupied[i] = occupied[i]
    out_longest_absent[i] = longest_absent[i]
    out_normal_impulse[i] = normal_impulse[i]
    out_tangent_impulse[i] = tangent_impulse[i]
    out_work[i] = work[i]
    out_slip[i] = slip[i]
    out_closing[i] = closing[i]
    out_midpoint[i] = midpoint[i]
    out_normal[i] = normal[i]


def check_drain_capture(device):
    if device.is_capturing:
        raise RuntimeError("acoustic pair drain cannot run during capture")


def close_staging(staging):
    if staging is None:
        return
    wp.synchronize()
    staging.device_arrays.clear()
    staging.host_arrays.clear()
    staging.device_buffer = None
    staging.host_buffer = None


def _typed_views(buffer, specs, torch):
    views = {}
    offset = 0
    for name, dtype, count in specs:
        width = wp.types.type_size_in_bytes(dtype) // 4
        values = buffer[offset:offset + width * count]
        views[name] = _typed_values(values, dtype, count, torch)
        offset += width * count
    return views


def _typed_values(values, dtype, count, torch):
    if dtype is wp.int32:
        return values
    values = values.view(torch.float32)
    if dtype is wp.vec3:
        return values.view(count, -1)
    return values


class PinnedPairStaging:
    """Own fixed contiguous device and pinned host drain storage."""

    def __init__(self, device, capacity):
        import torch

        from . import newton_contact_accumulator_kernels as kernels

        self._torch = torch
        self.device = wp.get_device(device)
        self.capacity = capacity
        specs = (
            *kernels.DRAIN_SPECS,
            *((name, dtype, capacity)
              for name, dtype, _fill in kernels.PAIR_SPECS),
        )
        units = sum(wp.types.type_size_in_bytes(dtype) // 4 * count
                    for _name, dtype, count in specs)
        self.device_buffer = torch.empty(
            units, dtype=torch.int32, device=torch.device(str(device)))
        self.host_buffer = torch.empty(
            units, dtype=torch.int32, pin_memory=True)
        device_views = _typed_views(self.device_buffer, specs, torch)
        host_views = _typed_views(self.host_buffer, specs, torch)
        self.device_arrays = {
            name: wp.from_torch(device_views[name], dtype=dtype)
            for name, dtype, _count in specs
        }
        self.host_arrays = {
            name: view.numpy() for name, view in host_views.items()
        }

    def drain(self, arrays, drain_arrays, stream):
        from . import newton_contact_accumulator_kernels as kernels

        packed = self.device_arrays
        inputs = [*(drain_arrays[name] for name, _dtype, _count
                    in kernels.DRAIN_SPECS)]
        inputs.extend(arrays[name] for name in kernels.PAIR_FIELDS)
        outputs = [*(packed[name] for name, _dtype, _count
                     in kernels.DRAIN_SPECS)]
        outputs.extend(packed[name] for name in kernels.PAIR_FIELDS)
        wp.launch(
            pack_pair_summary, dim=self.capacity,
            inputs=inputs, outputs=outputs, device=self.device,
        )
        torch_stream = wp.stream_to_torch(stream)
        with self._torch.cuda.stream(torch_stream):
            self.host_buffer.copy_(self.device_buffer, non_blocking=True)
        wp.synchronize_stream(stream)
        return self.host_arrays
