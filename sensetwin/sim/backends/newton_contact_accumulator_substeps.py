"""Opt-in device recording of canonical shape-pair substep impulses."""
from __future__ import annotations

import warp as wp

from .newton_contact_accumulator_geometry import (
    _contact_world, _first_contact_values,
)
from .newton_contact_accumulator_schema import F32, I32, Spatial, V3, Xform
from .newton_contact_accumulator_work import mean_speeds


@wp.kernel(enable_backward=False)
def record_substep_pairs(
    contact_max: int, current_substep: I32, capture_sequence: I32, count: I32,
    sample_index: wp.array(dtype=int), time_s: wp.array(dtype=wp.float64),
    substep_dt: wp.float64,
    shapes_a: I32, shapes_b: I32, points_a: V3, points_b: V3,
    normals: V3, forces: Spatial, shape_body: I32, shape_world: I32,
    body_q: Xform, body_qd: Spatial, first_row: I32,
    normal_impulse: wp.array(dtype=float),
    tangent_impulse: wp.array(dtype=wp.vec3),
    work: V3, weighted: V3,
    ring_capacity: int, ring_count: I32, overflowed: I32,
    out_sequence: wp.array(dtype=int), out_sample: wp.array(dtype=int),
    out_world: wp.array(dtype=int), out_shape0: wp.array(dtype=int),
    out_shape1: wp.array(dtype=int), out_body0: wp.array(dtype=int),
    out_body1: wp.array(dtype=int), out_time: wp.array(dtype=wp.float64),
    out_index: wp.array(dtype=int), out_normal: wp.array(dtype=float),
    out_tangent: wp.array(dtype=wp.vec3), out_work: wp.array(dtype=float),
    out_slip: wp.array(dtype=float), out_direction: wp.array(dtype=wp.vec3),
    out_midpoint: V3, out_roll: F32, out_spin: F32, out_speed: F32,
    out_roll_speed: F32, out_spin_speed: F32, out_order: I32,
):
    slot = wp.tid()
    row = first_row[slot]
    if row < 0 or row >= contact_max:
        return
    sequence = wp.atomic_add(ring_count, 0, 1)
    if sequence >= ring_capacity:
        overflowed[0] = 1
        return
    _closing, midpoint, direction = _first_contact_values(
        row, count, shapes_a, shapes_b, points_a, points_b, normals,
        forces, shape_body, shape_world, body_q, body_qd)
    world = _contact_world(shape_world, shapes_a[row], shapes_b[row])
    canonical_a = wp.min(shapes_a[row], shapes_b[row])
    canonical_b = wp.max(shapes_a[row], shapes_b[row])
    target = sequence % ring_capacity
    out_order[target] = sequence
    out_sequence[target] = capture_sequence[0]
    out_sample[target] = sample_index[0]
    out_world[target] = world
    out_shape0[target] = canonical_a
    out_shape1[target] = canonical_b
    out_body0[target] = shape_body[canonical_a]
    out_body1[target] = shape_body[canonical_b]
    out_time[target] = time_s[0] + wp.float64(
        current_substep[0] + 1) * substep_dt
    out_index[target] = current_substep[0]
    out_normal[target] = normal_impulse[slot]
    out_tangent[target] = tangent_impulse[slot]
    speeds = mean_speeds(weighted[slot], normal_impulse[slot])
    out_work[target] = work[slot][0]
    out_roll[target] = work[slot][1]
    out_spin[target] = work[slot][2]
    out_slip[target] = speeds[0] * wp.float32(substep_dt)
    out_speed[target] = speeds[0]
    out_roll_speed[target] = speeds[1]
    out_spin_speed[target] = speeds[2]
    out_direction[target] = direction
    out_midpoint[target] = midpoint
