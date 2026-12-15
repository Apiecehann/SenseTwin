"""Warp scratch lifecycle for positive pair-impact runs."""
from __future__ import annotations

import warp as wp

from .newton_contact_accumulator_geometry import (
    _canonical_row, _first_contact_values, _relative_angular_velocity,
    _relative_velocity,
)
from .newton_contact_accumulator_schema import (
    F32, I32, Spatial, V3, Xform,
)


@wp.func
def _claim_run(
    capacity: int, states: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
):
    index = wp.atomic_add(indices, 0, 1)
    if index >= capacity:
        return -1
    wp.atomic_exch(states, index, 1)
    return index


@wp.func
def _store_run(
    slot: int, index: int, world: I32, shape0: I32, shape1: I32,
    first: I32, impulse: F32, closing: F32, midpoint: V3, normal: V3,
    peak: F32, peak_index: I32, rise: F32, peak_force: F32,
    post_velocity: V3, post_angular: V3,
    out_world: I32, out_shape0: I32, out_shape1: I32,
    out_first: I32, out_impulse: F32, out_closing: F32,
    out_midpoint: V3, out_normal: V3, out_peak: F32, out_peak_index: I32,
    out_rise: F32, out_peak_force: F32,
    out_post_velocity: V3, out_post_angular: V3,
):
    out_world[index] = world[slot]
    out_shape0[index] = shape0[slot]
    out_shape1[index] = shape1[slot]
    out_first[index] = first[slot]
    out_impulse[index] = impulse[slot]
    out_closing[index] = closing[slot]
    out_midpoint[index] = midpoint[slot]
    out_normal[index] = normal[slot]
    out_peak[index] = peak[slot]
    out_peak_index[index] = peak_index[slot]
    out_rise[index] = rise[slot]
    out_peak_force[index] = peak_force[slot]
    out_post_velocity[index] = post_velocity[slot]
    out_post_angular[index] = post_angular[slot]


@wp.func
def _close_run(
    slot: int, capacity: int, world: I32, shape0: I32, shape1: I32,
    active: I32, first: I32, impulse: F32, closing: F32,
    midpoint: V3, normal: V3, peak: F32, peak_index: I32, rise: F32,
    peak_force: F32,
    post_velocity: V3, post_angular: V3,
    states: I32, indices: I32,
    out_world: I32, out_shape0: I32, out_shape1: I32,
    out_first: I32, out_impulse: F32, out_closing: F32,
    out_midpoint: V3, out_normal: V3, out_peak: F32, out_peak_index: I32,
    out_rise: F32, out_peak_force: F32,
    out_post_velocity: V3, out_post_angular: V3,
    overflowed: I32, dropped_runs: I32,
):
    if active[slot] < 0:
        return
    index = _claim_run(capacity, states, indices)
    if index < 0:
        overflowed[0] = 1
        wp.atomic_add(dropped_runs, 0, 1)
    else:
        _store_run(
            slot, index, world, shape0, shape1, first, impulse, closing,
            midpoint, normal, peak, peak_index, rise, peak_force,
            post_velocity, post_angular,
            out_world, out_shape0, out_shape1, out_first, out_impulse,
            out_closing, out_midpoint, out_normal, out_peak, out_peak_index,
            out_rise, out_peak_force, out_post_velocity, out_post_angular)
    active[slot] = -1


@wp.func
def _start_run(
    slot: int, substep: int, row: int, substep_impulse: F32,
    count: I32, shapes_a: I32, shapes_b: I32,
    points_a: V3, points_b: V3, normals: V3, forces: Spatial,
    shape_body: I32, shape_world: I32, body_q: Xform, body_qd: Spatial,
    first: I32, impulse: F32, closing: F32,
    midpoint: V3, normal: V3, peak: F32, peak_index: I32, rise: F32,
    peak_force: F32, run_impulse: F32, dt: float,
):
    value, point, direction = _first_contact_values(
        row, count, shapes_a, shapes_b, points_a, points_b, normals,
        forces, shape_body, shape_world, body_q, body_qd)
    first[slot] = substep
    impulse[slot] = substep_impulse[slot]
    closing[slot] = value
    midpoint[slot] = point
    normal[slot] = direction
    peak[slot] = 0.0
    peak_index[slot] = substep
    rise[slot] = substep_impulse[slot]
    peak_force[slot] = rise[slot] / dt
    run_impulse[slot] = 0.0


@wp.func
def _update_run(
    slot: int, run_capacity: int, positive_row: int,
    substep: int, positive: bool,
    substep_impulse: F32,
    count: I32, shapes_a: I32, shapes_b: I32,
    points_a: V3, points_b: V3, normals: V3, forces: Spatial,
    shape_body: I32, shape_world: I32, body_q: Xform, body_qd: Spatial,
    world: I32, shape0: I32, shape1: I32,
    active: I32, first: I32, impulse: F32, closing: F32,
    midpoint: V3, normal: V3, peak: F32, peak_index: I32, rise: F32,
    peak_force: F32, run_impulse: F32, dt: float,
    post_velocity: V3, post_angular: V3,
    states: I32, indices: I32,
    out_world: I32, out_shape0: I32, out_shape1: I32,
    out_first: I32, out_impulse: F32, out_closing: F32,
    out_midpoint: V3, out_normal: V3, out_peak: F32, out_peak_index: I32,
    out_rise: F32, out_peak_force: F32,
    out_post_velocity: V3, out_post_angular: V3,
    overflowed: I32, dropped_runs: I32,
):
    if positive_row >= count[0]:
        return
    _continue_run(
        slot, run_capacity, substep, positive,
        world, shape0, shape1, active, first, impulse, closing, midpoint,
        normal, peak, peak_index, rise, peak_force, post_velocity,
        post_angular,
        states, indices,
        out_world, out_shape0, out_shape1, out_first, out_impulse, out_closing,
        out_midpoint, out_normal, out_peak, out_peak_index, out_rise,
        out_peak_force, out_post_velocity, out_post_angular, overflowed,
        dropped_runs)
    if not positive:
        return
    _open_run(
        slot, substep, positive_row, substep_impulse,
        count, shapes_a, shapes_b, points_a, points_b, normals, forces,
        shape_body, shape_world, body_q, body_qd,
        active, first, impulse, closing, midpoint, normal, peak, peak_index,
        rise, peak_force, run_impulse, dt)
    run_impulse[slot] += substep_impulse[slot]
    _world, a, b, p0, p1, _normal, _force = _canonical_row(
        positive_row, count[0], shapes_a, shapes_b, points_a, points_b,
        normals, forces, shape_body, shape_world, body_q)
    relative = _relative_velocity(
        a, b, p0, p1, shape_body, body_q, body_qd)
    angular = _relative_angular_velocity(a, b, shape_body, body_qd)
    _update_peak(substep_impulse, peak, peak_index, rise, peak_force,
                 run_impulse, slot, substep, dt, post_velocity, post_angular,
                 relative, angular)
    active[slot] = substep


@wp.func
def _update_peak(substep_impulse: F32, peak: F32, peak_index: I32,
                  rise: F32, peak_force: F32, run_impulse: F32,
                  slot: int, substep: int, dt: float,
                  post_velocity: V3, post_angular: V3,
                  relative: wp.vec3, angular: wp.vec3):
    value = substep_impulse[slot]
    if value > peak[slot]:
        peak[slot] = value
        peak_index[slot] = substep
        rise[slot] = run_impulse[slot]
        peak_force[slot] = value / dt
        post_velocity[slot] = relative
        post_angular[slot] = angular


@wp.func
def _continue_run(
    slot: int, run_capacity: int, substep: int, positive: bool,
    world: I32, shape0: I32, shape1: I32,
    active: I32, first: I32, impulse: F32, closing: F32,
    midpoint: V3, normal: V3, peak: F32, peak_index: I32, rise: F32,
    peak_force: F32,
    post_velocity: V3, post_angular: V3,
    states: I32, indices: I32,
    out_world: I32, out_shape0: I32, out_shape1: I32,
    out_first: I32, out_impulse: F32, out_closing: F32,
    out_midpoint: V3, out_normal: V3, out_peak: F32, out_peak_index: I32,
    out_rise: F32, out_peak_force: F32,
    out_post_velocity: V3, out_post_angular: V3,
    overflowed: I32, dropped_runs: I32,
):
    if positive and active[slot] == substep - 1:
        return
    _close_run(
        slot, run_capacity, world, shape0, shape1,
        active, first, impulse, closing, midpoint, normal, peak, peak_index,
        rise, peak_force, post_velocity, post_angular, states, indices,
        out_world, out_shape0, out_shape1,
        out_first, out_impulse, out_closing, out_midpoint, out_normal,
        out_peak, out_peak_index, out_rise, out_peak_force, out_post_velocity,
        out_post_angular, overflowed, dropped_runs)


@wp.func
def _open_run(
    slot: int, substep: int, row: int, substep_impulse: F32,
    count: I32, shapes_a: I32, shapes_b: I32,
    points_a: V3, points_b: V3, normals: V3, forces: Spatial,
    shape_body: I32, shape_world: I32, body_q: Xform, body_qd: Spatial,
    active: I32, first: I32, impulse: F32, closing: F32,
    midpoint: V3, normal: V3, peak: F32, peak_index: I32, rise: F32,
    peak_force: F32, run_impulse: F32, dt: float,
):
    if active[slot] >= 0:
        return
    _start_run(
        slot, substep, row, substep_impulse,
        count, shapes_a, shapes_b, points_a, points_b, normals, forces,
        shape_body, shape_world, body_q, body_qd,
        first, impulse, closing, midpoint, normal, peak, peak_index, rise,
        peak_force, run_impulse, dt)
