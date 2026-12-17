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


def _launch_pack(arrays, drain_arrays, packed, device, capacity):
    from . import newton_contact_accumulator_kernels as kernels

    names = tuple(name for name, _dtype, _count in kernels.DRAIN_SPECS[:6])
    inputs = [drain_arrays[name] for name in names]
    inputs.extend(arrays[name] for name in kernels.PAIR_FIELDS)
    inputs.extend(drain_arrays[name]
                  for name in kernels.INVALID_NORMAL_FIELDS)
    outputs = [packed[name] for name in names]
    outputs.extend(packed[name] for name in kernels.INVALID_NORMAL_FIELDS)
    outputs.extend(packed[name] for name in kernels.PAIR_FIELDS)
    wp.launch(
        kernels.pack_pair_summary, dim=capacity,
        inputs=inputs, outputs=outputs, device=device,
    )


def _launch_run_pack(run_arrays, drain_arrays, packed, device, capacity):
    from . import newton_contact_accumulator_kernels as kernels

    names = tuple(name for name, _dtype, _fill in kernels.RUN_SPECS)
    outputs = tuple(
        packed[name] for name in (
            *(f"run_{name}" for name in kernels.RUN_FIELDS),
            "impact_run_count"))
    inputs = (
        drain_arrays["impact_run_count"],
        *(run_arrays[name] for name in names),
    )
    wp.launch(
        kernels.pack_pair_impact_runs, dim=capacity,
        inputs=list(inputs), outputs=list(outputs), device=device,
    )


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
    staging._drain_streams.clear()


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

    def __init__(self, device, capacity, run_capacity):
        import torch

        from . import newton_contact_accumulator_kernels as kernels

        self._torch = torch
        self.device = wp.get_device(device)
        self.capacity = capacity
        self.run_capacity = run_capacity
        self._drain_streams = {}
        specs = (
            *kernels.DRAIN_SPECS,
            *((name, dtype, capacity)
              for name, dtype, _fill in kernels.PAIR_SPECS),
            *((f"run_{name}", dtype, run_capacity)
              for name, dtype, _fill in kernels.RUN_SPECS),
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

    def drain(self, arrays, drain_arrays, stream, run_arrays=None):
        _launch_pack(
            arrays, drain_arrays, self.device_arrays,
            self.device, self.capacity,
        )
        if run_arrays is not None:
            _launch_run_pack(
                run_arrays, drain_arrays, self.device_arrays,
                self.device, self.run_capacity,
            )
        torch_stream = wp.stream_to_torch(stream)
        # Keep the stream alive until the pinned host buffer is released.
        self._drain_streams[torch_stream.cuda_stream] = torch_stream
        with self._torch.cuda.stream(torch_stream):
            self.host_buffer.copy_(self.device_buffer, non_blocking=True)
        wp.synchronize_stream(stream)
        return self.host_arrays
