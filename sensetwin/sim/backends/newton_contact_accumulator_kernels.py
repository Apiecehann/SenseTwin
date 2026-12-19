"""Fixed-table Warp kernels for device-side acoustic pair accumulation."""
from __future__ import annotations

import warp as wp

from .newton_contact_accumulator_geometry import _canonical_row
from .newton_contact_accumulator_occupancy import (
    _finish_absent, _finish_occupied,
)
from .newton_contact_accumulator_runs import _close_run, _update_run
from .newton_contact_accumulator_schema import (
    DRAIN_SPECS, F32, I32, INVALID_NORMAL_FIELDS, PAIR_FIELDS, PAIR_SPECS,
    RUN_COLUMNS, RUN_FIELDS, RUN_SCRATCH_SPECS, RUN_SPECS, Spatial, V3, Xform,
)
from .newton_contact_accumulator_staging import _find_or_insert
from . import newton_contact_accumulator_work as work_ops
from .newton_contact_accumulator_points import PointTable, clock, record
from .newton_contact_inactivity import SolverEvidence, check_invalid


@wp.kernel(enable_backward=False)
def begin_pair_capture(
    contact_max: int, dt: wp.float64, substep_index: int,
    table: PointTable, count: I32,
    first_row: I32, first_positive_row: I32, capacity: int,
    substep_count: I32,
    capture_sequence: I32,
    duration_s: F32,
    current_substep: I32,
    out_substep_impulse: F32, tangent: V3, work: V3, weighted: V3,
):
    i = wp.tid()
    first_row[i] = contact_max
    first_positive_row[i] = contact_max
    out_substep_impulse[i] = 0.0
    tangent[i] = wp.vec3()
    work[i] = wp.vec3()
    weighted[i] = wp.vec3()
    if i == 0:
        if substep_index < 0:
            current_substep[0] = substep_count[0]
        else:
            current_substep[0] = max(substep_index, substep_count[0])
        added = current_substep[0] + 1 - substep_count[0]
        clock(table, dt, count, contact_max)
        duration_s[0] += float(added) * wp.float32(dt)
        capture_sequence[0] += added
        substep_count[0] = current_substep[0] + 1


@wp.kernel(enable_backward=False)
def accumulate_pair_rows(
    count: I32, shapes_a: I32, shapes_b: I32,
    points_a: V3, points_b: V3, normals: V3, forces: Spatial,
    shape_body: I32, shape_world: I32, body_q: Xform, body_qd: Spatial,
    capacity: int, dt: float, states: I32, first_row: I32,
    overflowed: I32, dropped_rows: I32, out_substep_impulse: F32,
    invalid_count: I32, invalid_row: I32, invalid_world: I32,
    invalid_shape0: I32, invalid_shape1: I32, invalid_normal: V3,
    com: V3, evidence: SolverEvidence, table: PointTable, post: Spatial,
    out_world: I32, out_shape0: I32, out_shape1: I32,
    tangent: V3, work: V3, weighted: V3, first_positive_row: I32,
):
    i = wp.tid()
    world, a, b, p0, p1, normal, force = _canonical_row(
        i, count[0], shapes_a, shapes_b, points_a, points_b, normals,
        forces, shape_body, shape_world, body_q)
    if a < 0:
        check_invalid(
            evidence, i, count[0], normals[i], forces[i],
            shapes_a, shapes_b, shape_world,
            invalid_count, invalid_row, invalid_world,
            invalid_shape0, invalid_shape1, invalid_normal)
        return
    slot = _find_or_insert(
        world, a, b, capacity, states, out_world, out_shape0, out_shape1)
    if _overflow(slot, overflowed, dropped_rows):
        return
    wp.atomic_min(first_row, slot, i)
    point = 0.5 * (p0 + p1)
    torque, velocity, angular = work_ops.point_evidence(
        a, b, point, forces[i], shapes_a[i], shape_body, body_q, body_qd, com)
    record(table, i, world, a, b, shape_body, point, normal,
           force, torque, velocity, angular, body_q, post, com)
    impulse, shear, loss, speeds = work_ops.resistance(
        force, torque, normal, velocity, angular, dt)
    wp.atomic_add(out_substep_impulse, slot, impulse)
    _mark_positive(first_positive_row, slot, i, impulse)
    wp.atomic_add(tangent, slot, shear)
    wp.atomic_add(work, slot, loss)
    wp.atomic_add(weighted, slot, speeds)


@wp.func
def _overflow(slot: int, overflowed: I32, dropped_rows: I32):
    if slot < 0:
        overflowed[0] = 1
        wp.atomic_add(dropped_rows, 0, 1)
    return slot < 0


@wp.func
def _mark_positive(first_positive_row: I32, slot: int, row: int,
                   impulse: float):
    if impulse > 0.0:
        wp.atomic_min(first_positive_row, slot, row)


@wp.kernel(enable_backward=False)
def finish_pair_capture(
    contact_max: int, run_capacity: int, current_substep: I32, count: I32,
    shapes_a: I32, shapes_b: I32, points_a: V3, points_b: V3,
    normals: V3, forces: Spatial, shape_body: I32, shape_world: I32,
    body_q: Xform, body_qd: Spatial, first_row: I32, first_positive_row: I32,
    dt: float, mask_words: int, substep_impulse: F32,
    tangent: V3, work: V3, weighted: V3,
    total_normal: F32, total_tangent: V3, total_work: V3,
    total_weighted: V3, distance: F32,
    out_first_occupied: I32, out_last_occupied: I32, out_occupied: I32,
    out_longest_absent: I32, out_closing: F32,
    out_midpoint: V3, out_normal: V3,
    w0: I32, w1: I32, w2: I32, w3: I32,
    w4: I32, w5: I32, w6: I32, w7: I32,
    pair_world: I32, pair_shape0: I32, pair_shape1: I32,
    run_active: I32, run_first: I32, run_impulse: F32, run_closing: F32,
    run_midpoint: V3, run_normal: V3, run_peak: F32, run_peak_index: I32,
    run_rise: F32, run_peak_force: F32, run_total: F32,
    run_post_velocity: V3, run_post_angular: V3,
    run_states: I32, run_indices: I32,
    out_run_world: I32, out_run_shape0: I32, out_run_shape1: I32,
    out_run_first: I32, out_run_impulse: F32, out_run_closing: F32,
    out_run_midpoint: V3, out_run_normal: V3, out_run_peak: F32,
    out_run_peak_index: I32, out_run_rise: F32, out_run_peak_force: F32,
    out_run_post_velocity: V3, out_run_post_angular: V3,
    overflowed: I32, dropped_runs: I32,
):
    i = wp.tid()
    substep_index = current_substep[0]
    row = first_row[i]
    occupied = row >= 0 and row < contact_max
    if occupied:
        total_normal[i] += substep_impulse[i]
        total_tangent[i] += tangent[i]
        total_work[i] += work[i]
        total_weighted[i] += weighted[i]
        distance[i] += dt * work_ops.mean_speeds(
            weighted[i], substep_impulse[i])[0]
        _finish_occupied(
            i, row, substep_index, dt, mask_words, count,
            shapes_a, shapes_b, points_a, points_b, normals, forces,
            shape_body, shape_world, body_q, body_qd,
            out_first_occupied, out_last_occupied, out_occupied,
            out_closing, out_midpoint, out_normal,
            w0, w1, w2, w3, w4, w5, w6, w7,
            substep_impulse)
    else:
        _finish_absent(
            i, substep_index, out_last_occupied, out_longest_absent)
    _update_run(
        i, run_capacity, first_positive_row[i], substep_index,
        occupied and substep_impulse[i] > 0.0, substep_impulse,
        count, shapes_a, shapes_b, points_a, points_b, normals, forces,
        shape_body, shape_world, body_q, body_qd,
        pair_world, pair_shape0, pair_shape1,
        run_active, run_first, run_impulse, run_closing,
        run_midpoint, run_normal, run_peak, run_peak_index, run_rise,
        run_peak_force, run_total, dt, run_post_velocity, run_post_angular,
        run_states, run_indices, out_run_world, out_run_shape0,
        out_run_shape1, out_run_first, out_run_impulse, out_run_closing,
        out_run_midpoint, out_run_normal, out_run_peak,
        out_run_peak_index, out_run_rise, out_run_peak_force,
        out_run_post_velocity, out_run_post_angular, overflowed, dropped_runs)


@wp.kernel(enable_backward=False)
def pack_pair_summary(
    substep_count: I32, capture_sequence: I32, duration_s: F32,
    overflowed: I32, dropped_rows: I32, dropped_impact_runs: I32,
    world: I32,
    shape0: I32, shape1: I32, first_occupied: I32, last_occupied: I32,
    occupied: I32, longest_absent: I32, normal_impulse: F32,
    tangent_impulse: V3, work: V3, weighted: V3, slip: F32,
    closing: F32, midpoint: V3, normal: V3,
    w0: I32, w1: I32, w2: I32, w3: I32,
    w4: I32, w5: I32, w6: I32, w7: I32,
    invalid_count: I32, invalid_row: I32, invalid_world: I32,
    invalid_shape0: I32, invalid_shape1: I32, invalid_normal: V3,
    out_substep_count: I32, out_capture_sequence: I32, out_duration_s: F32,
    out_overflowed: I32, out_dropped_rows: I32,
    out_dropped_impact_runs: I32,
    out_invalid_count: I32, out_invalid_row: I32, out_invalid_world: I32,
    out_invalid_shape0: I32, out_invalid_shape1: I32,
    out_invalid_normal: V3,
    out_world: I32, out_shape0: I32, out_shape1: I32,
    out_first_occupied: I32, out_last_occupied: I32,
    out_occupied: I32, out_longest_absent: I32, out_normal_impulse: F32,
    out_tangent_impulse: V3, out_work: V3, out_weighted: V3, out_slip: F32,
    out_closing: F32, out_midpoint: V3, out_normal: V3,
    ow0: I32, ow1: I32, ow2: I32, ow3: I32,
    ow4: I32, ow5: I32, ow6: I32, ow7: I32,
):
    i = wp.tid()
    if i == 0:
        out_substep_count[0] = substep_count[0]
        out_capture_sequence[0] = capture_sequence[0]
        out_duration_s[0] = duration_s[0]
        out_overflowed[0] = overflowed[0]
        out_dropped_rows[0] = dropped_rows[0]
        out_dropped_impact_runs[0] = dropped_impact_runs[0]
        out_invalid_count[0] = invalid_count[0]
        out_invalid_row[0] = invalid_row[0]
        out_invalid_world[0] = invalid_world[0]
        out_invalid_shape0[0] = invalid_shape0[0]
        out_invalid_shape1[0] = invalid_shape1[0]
        out_invalid_normal[0] = invalid_normal[0]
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
    out_weighted[i] = weighted[i]
    out_slip[i] = slip[i]
    out_closing[i] = closing[i]
    out_midpoint[i] = midpoint[i]
    out_normal[i] = normal[i]
    ow0[i] = w0[i]
    ow1[i] = w1[i]
    ow2[i] = w2[i]
    ow3[i] = w3[i]
    ow4[i] = w4[i]
    ow5[i] = w5[i]
    ow6[i] = w6[i]
    ow7[i] = w7[i]


@wp.kernel(enable_backward=False)
def pack_pair_impact_runs(
    run_count: I32,
    world: I32, shape0: I32, shape1: I32, first: I32,
    impulse: F32, closing: F32, midpoint: V3, normal: V3,
    peak: F32, peak_index: I32, rise: F32, peak_force: F32,
    post_velocity: V3, post_angular: V3,
    out_world: I32,
    out_shape0: I32, out_shape1: I32, out_first: I32,
    out_impulse: F32, out_closing: F32, out_midpoint: V3, out_normal: V3,
    out_peak: F32, out_peak_index: I32, out_rise: F32, out_peak_force: F32,
    out_post_velocity: V3, out_post_angular: V3,
    out_count: I32,
):
    i = wp.tid()
    if i == 0:
        out_count[0] = run_count[0]
    if i >= run_count[0]:
        return
    out_world[i] = world[i]
    out_shape0[i] = shape0[i]
    out_shape1[i] = shape1[i]
    out_first[i] = first[i]
    out_impulse[i] = impulse[i]
    out_closing[i] = closing[i]
    out_midpoint[i] = midpoint[i]
    out_normal[i] = normal[i]
    out_peak[i] = peak[i]
    out_peak_index[i] = peak_index[i]
    out_rise[i] = rise[i]
    out_peak_force[i] = peak_force[i]
    out_post_velocity[i] = post_velocity[i]
    out_post_angular[i] = post_angular[i]


@wp.kernel(enable_backward=False)
def finalize_pair_impact_runs(
    capacity: int, world: I32, shape0: I32, shape1: I32,
    active: I32, first: I32, impulse: F32, closing: F32,
    midpoint: V3, normal: V3, peak: F32, peak_index: I32, rise: F32,
    peak_force: F32, post_velocity: V3, post_angular: V3,
    states: I32, indices: I32,
    out_world: I32, out_shape0: I32, out_shape1: I32,
    out_first: I32, out_impulse: F32, out_closing: F32,
    out_midpoint: V3, out_normal: V3, out_peak: F32, out_peak_index: I32,
    out_rise: F32, out_peak_force: F32,
    out_post_velocity: V3, out_post_angular: V3,
    overflowed: I32, dropped_runs: I32,
):
    slot = wp.tid()
    _close_run(
        slot, capacity, world, shape0, shape1, active, first, impulse,
        closing, midpoint, normal, peak, peak_index, rise, peak_force,
        post_velocity, post_angular,
        states, indices,
        out_world, out_shape0, out_shape1, out_first, out_impulse,
        out_closing, out_midpoint, out_normal, out_peak, out_peak_index,
        out_rise, out_peak_force, out_post_velocity, out_post_angular,
        overflowed, dropped_runs)
