"""Contiguous pinned staging for one bounded substep-force drain."""
from __future__ import annotations

import warp as wp

from .newton_contact_accumulator_schema import (
    F32, SUBSTEP_PACK_ORDER, SUBSTEP_SPECS,
)


@wp.kernel(enable_backward=False)
def pack_substep_forces(
    source_order: wp.array(dtype=int),
    source_sequence: wp.array(dtype=int), source_sample: wp.array(dtype=int),
    source_world: wp.array(dtype=int), source_shape0: wp.array(dtype=int),
    source_shape1: wp.array(dtype=int), source_body0: wp.array(dtype=int),
    source_body1: wp.array(dtype=int),
    source_time: wp.array(dtype=wp.float64),
    source_index: wp.array(dtype=int), source_normal: wp.array(dtype=float),
    source_tangent: wp.array(dtype=wp.vec3), source_work: F32,
    source_slip: wp.array(dtype=float),
    source_direction: wp.array(dtype=wp.vec3),
    source_midpoint: wp.array(dtype=wp.vec3),
    source_roll: F32, source_spin: F32, source_speed: F32,
    source_roll_speed: F32, source_spin_speed: F32,
    capture_sequence: wp.array(dtype=int), capacity: int, count: int,
    target_sequence: wp.array(dtype=int), target_sample: wp.array(dtype=int),
    target_world: wp.array(dtype=int), target_shape0: wp.array(dtype=int),
    target_shape1: wp.array(dtype=int), target_body0: wp.array(dtype=int),
    target_body1: wp.array(dtype=int),
    target_time: wp.array(dtype=wp.float64),
    target_index: wp.array(dtype=int), target_normal: wp.array(dtype=float),
    target_tangent: wp.array(dtype=wp.vec3), target_work: F32,
    target_slip: wp.array(dtype=float),
    target_direction: wp.array(dtype=wp.vec3),
    target_midpoint: wp.array(dtype=wp.vec3),
    target_roll: F32, target_spin: F32, target_speed: F32,
    target_roll_speed: F32, target_spin_speed: F32,
):
    i = wp.tid()
    if i >= count:
        return
    source = source_order[i]
    target_sequence[source] = capture_sequence[0]
    target_sample[source] = source_sample[source]
    target_world[source] = source_world[source]
    target_shape0[source] = source_shape0[source]
    target_shape1[source] = source_shape1[source]
    target_body0[source] = source_body0[source]
    target_body1[source] = source_body1[source]
    target_time[source] = source_time[source]
    target_index[source] = source_index[source]
    target_normal[source] = source_normal[source]
    target_tangent[source] = source_tangent[source]
    target_work[source] = source_work[source]
    target_slip[source] = source_slip[source]
    target_direction[source] = source_direction[source]
    target_midpoint[source] = source_midpoint[source]
    target_roll[source] = source_roll[source]
    target_spin[source] = source_spin[source]
    target_speed[source] = source_speed[source]
    target_roll_speed[source] = source_roll_speed[source]
    target_spin_speed[source] = source_spin_speed[source]


class SubstepForceStaging:
    """Pack and synchronously copy one opt-in drain in a single transfer."""

    def __init__(self, device, capacity):
        import torch

        self._torch = torch
        self.device = device
        self.capacity = capacity
        units = sum(wp.types.type_size_in_bytes(dtype) // 4
                    for _name, dtype, _fill in SUBSTEP_SPECS)
        self.device_buffer = torch.empty(
            capacity * units, dtype=torch.int32, device=str(device))
        self.host_buffer = torch.empty(
            capacity * units, dtype=torch.int32, pin_memory=device.is_cuda)
        self.device_arrays = _views(self.device_buffer, capacity, torch)
        self.host_arrays = {
            name: values.numpy()
            for name, values in _views(
                self.host_buffer, capacity, torch).items()}

    def drain(self, arrays, count, source_order, capture_sequence):
        targets = self.device_arrays
        inputs = [source_order, *(
            arrays[name] for name in SUBSTEP_PACK_ORDER)]
        outputs = [targets[name] for name in SUBSTEP_PACK_ORDER]
        wp.launch(
            pack_substep_forces, dim=count,
            inputs=[*inputs, capture_sequence, self.capacity, count],
            outputs=outputs,
            device=self.device,
        )
        if not self.device.is_cuda:
            names = iter(SUBSTEP_PACK_ORDER)
            return {name: values[:count].numpy().copy()
                    for name, values in zip(names, outputs)}
        stream = wp.stream_to_torch(wp.get_stream(self.device))
        with self._torch.cuda.stream(stream):
            self.host_buffer.copy_(self.device_buffer, non_blocking=True)
        wp.synchronize_stream(self.device)
        return {name: values[:count]
                for name, values in self.host_arrays.items()}


def _views(buffer, capacity, torch):
    views = {}
    offset = 0
    for name, dtype, _fill in SUBSTEP_SPECS:
        width = wp.types.type_size_in_bytes(dtype) // 4
        end = offset + width * capacity
        values = buffer[offset:end]
        views[name] = _typed_view(values, dtype, capacity, torch)
        offset = end
    return views


def _typed_view(values, dtype, capacity, torch):
    if dtype is wp.int32:
        return values
    scalar = torch.float64 if dtype is wp.float64 else torch.float32
    return _vector_values(values.view(scalar), dtype, capacity)


def _vector_values(values, dtype, capacity):
    if dtype is wp.vec3:
        return values.view(capacity, -1)
    return values
