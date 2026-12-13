"""Fixed-table Warp kernels for device-side acoustic pair accumulation."""
from __future__ import annotations
import warp as wp
from .newton_contact_accumulator_staging import _find_or_insert
I32 = wp.array(dtype=wp.int32)
F32 = wp.array(dtype=wp.float32)
V3 = wp.array(dtype=wp.vec3)
Xform = wp.array(dtype=wp.transform)
Spatial = wp.array(dtype=wp.spatial_vector)
PAIR_SPECS = (
    ("world", wp.int32, -1), ("shape0", wp.int32, -1),
    ("shape1", wp.int32, -1), ("first_occupied", wp.int32, -1),
    ("last_occupied", wp.int32, -1),
    ("occupied_substeps", wp.int32, 0),
    ("longest_absent_substeps", wp.int32, 0),
    ("normal_impulse_ns", wp.float32, 0.0),
    ("tangential_impulse_ns", wp.vec3, 0.0),
    ("friction_work_j", wp.float32, 0.0),
    ("slip_distance_m", wp.float32, 0.0),
    ("first_closing_speed_m_s", wp.float32, 0.0),
    ("first_midpoint_world_m", wp.vec3, 0.0),
    ("first_normal_a_to_b", wp.vec3, 0.0),
    ("occupancy_word_0", wp.int32, 0), ("occupancy_word_1", wp.int32, 0),
    ("occupancy_word_2", wp.int32, 0), ("occupancy_word_3", wp.int32, 0),
    ("occupancy_word_4", wp.int32, 0), ("occupancy_word_5", wp.int32, 0),
    ("occupancy_word_6", wp.int32, 0), ("occupancy_word_7", wp.int32, 0),
    ("first_contact_normal_impulse_ns", wp.float32, 0.0),
)
PAIR_FIELDS = tuple(name for name, _dtype, _fill in PAIR_SPECS)
DRAIN_SPECS = (
    ("substep_count", wp.int32, 1), ("capture_sequence", wp.int32, 1),
    ("duration_s", wp.float32, 1), ("overflowed", wp.int32, 1),
    ("dropped_contact_rows", wp.int32, 1),
)
@wp.func
def _body_transform(body: int, body_q: Xform):
    if body < 0:
        return wp.transform_identity()
    return body_q[body]
@wp.func
def _endpoint(shape: int, point: wp.vec3, shape_body: I32, body_q: Xform):
    body = shape_body[shape]
    transform = _body_transform(body, body_q)
    return wp.transform_point(transform, point)
@wp.func
def _contact_world(shape_world: I32, a: int, b: int):
    world = shape_world[a]
    if world < 0:
        world = shape_world[b]
    return world
@wp.func
def _row_is_valid(i: int, count: int, a: int, b: int):
    return wp.int32(i < count) * wp.int32(a >= 0) * wp.int32(
        b >= 0) * wp.int32(a != b)
@wp.func
def _canonical_row(
    i: int, count: int, shapes_a: I32, shapes_b: I32,
    points_a: V3, points_b: V3, normals: V3, forces: Spatial,
    shape_body: I32, shape_world: I32, body_q: Xform,
):
    a = shapes_a[i]
    b = shapes_b[i]
    if _row_is_valid(i, count, a, b) == 0:
        return -1, -1, -1, wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
    world = _contact_world(shape_world, a, b)
    normal = normals[i]
    force = wp.spatial_top(forces[i])
    if a <= b:
        point0 = _endpoint(a, points_a[i], shape_body, body_q)
        point1 = _endpoint(b, points_b[i], shape_body, body_q)
        return world, a, b, point0, point1, normal, force
    point0 = _endpoint(b, points_b[i], shape_body, body_q)
    point1 = _endpoint(a, points_a[i], shape_body, body_q)
    return world, b, a, point0, point1, -normal, -force
@wp.func
def _point_velocity(body: int, point: wp.vec3,
                    body_q: Xform, body_qd: Spatial):
    if body < 0:
        return wp.vec3()
    velocity = body_qd[body]
    center = wp.transform_get_translation(body_q[body])
    angular = wp.spatial_bottom(velocity)
    return wp.spatial_top(velocity) + wp.cross(angular, point - center)
@wp.func
def _relative_velocity(
    shape0: int, shape1: int, point0: wp.vec3, point1: wp.vec3,
    shape_body: I32, body_q: Xform, body_qd: Spatial,
):
    body0 = shape_body[shape0]
    body1 = shape_body[shape1]
    velocity0 = _point_velocity(body0, point0, body_q, body_qd)
    velocity1 = _point_velocity(body1, point1, body_q, body_qd)
    return velocity0 - velocity1
@wp.kernel(enable_backward=False)
def begin_pair_capture(
    contact_max: int, dt: float, substep_index: int,
    first_row: I32, capacity: int,
    substep_count: I32,
    capture_sequence: I32,
    duration_s: F32,
    current_substep: I32,
    out_substep_impulse: F32,
):
    i = wp.tid()
    first_row[i] = contact_max
    out_substep_impulse[i] = 0.0
    if i == 0:
        current_substep[0] = max(substep_index, substep_count[0])
        added = current_substep[0] + 1 - substep_count[0]
        duration_s[0] += float(added) * dt
        capture_sequence[0] += added
        substep_count[0] = current_substep[0] + 1
@wp.kernel(enable_backward=False)
def accumulate_pair_rows(
    count: I32, shapes_a: I32, shapes_b: I32,
    points_a: V3, points_b: V3, normals: V3, forces: Spatial,
    shape_body: I32, shape_world: I32, body_q: Xform, body_qd: Spatial,
    capacity: int, dt: float, states: I32, first_row: I32,
    overflowed: I32, dropped_rows: I32, out_substep_impulse: F32,
    out_world: I32, out_shape0: I32, out_shape1: I32,
    out_normal_impulse: F32, out_tangent_impulse: V3,
    out_work: F32, out_slip: F32,
):
    i = wp.tid()
    world, a, b, p0, p1, normal, force = _canonical_row(
        i, count[0], shapes_a, shapes_b, points_a, points_b, normals,
        forces, shape_body, shape_world, body_q)
    if a < 0:
        return
    slot = _find_or_insert(
        world, a, b, capacity, states, out_world, out_shape0, out_shape1)
    if slot < 0:
        overflowed[0] = 1
        wp.atomic_add(dropped_rows, 0, 1)
        return
    wp.atomic_min(first_row, slot, i)
    relative = _relative_velocity(
        a, b, p0, p1, shape_body, body_q, body_qd)
    normal_force = wp.dot(force, normal)
    tangent_force = force - normal_force * normal
    tangent_velocity = relative - wp.dot(relative, normal) * normal
    normal_impulse = max(0.0, -normal_force) * dt
    work = max(0.0, -wp.dot(tangent_force, relative)) * dt
    slip = wp.length(tangent_velocity) * dt
    wp.atomic_add(out_normal_impulse, slot, normal_impulse)
    wp.atomic_add(out_substep_impulse, slot, normal_impulse)
    wp.atomic_add(out_tangent_impulse, slot, tangent_force * dt)
    wp.atomic_add(out_work, slot, work)
    wp.atomic_add(out_slip, slot, slip)
@wp.func
def _first_contact_values(
    row: int, count: I32, shapes_a: I32, shapes_b: I32,
    points_a: V3, points_b: V3, normals: V3, forces: Spatial,
    shape_body: I32, shape_world: I32, body_q: Xform, body_qd: Spatial,
):
    _world, a, b, p0, p1, normal, _force = _canonical_row(
        row, count[0], shapes_a, shapes_b, points_a, points_b, normals,
        forces, shape_body, shape_world, body_q)
    relative = _relative_velocity(
        a, b, p0, p1, shape_body, body_q, body_qd)
    closing = max(0.0, -wp.dot(relative, normal))
    return closing, 0.5 * (p0 + p1), normal
@wp.func
def _set_mask_word(i: int, word: int, bit: int,
                   w0: I32, w1: I32, w2: I32, w3: I32,
                   w4: I32, w5: I32, w6: I32, w7: I32):
    value = 1 << bit
    w0[i] = w0[i] | wp.int32(word == 0) * value
    w1[i] = w1[i] | wp.int32(word == 1) * value
    w2[i] = w2[i] | wp.int32(word == 2) * value
    w3[i] = w3[i] | wp.int32(word == 3) * value
    w4[i] = w4[i] | wp.int32(word == 4) * value
    w5[i] = w5[i] | wp.int32(word == 5) * value
    w6[i] = w6[i] | wp.int32(word == 6) * value
    w7[i] = w7[i] | wp.int32(word == 7) * value
@wp.func
def _finish_occupied(
    i: int, row: int, substep_index: int, dt: float, mask_words: int,
    count: I32, shapes_a: I32, shapes_b: I32,
    points_a: V3, points_b: V3, normals: V3, forces: Spatial,
    shape_body: I32, shape_world: I32, body_q: Xform, body_qd: Spatial,
    out_first_occupied: I32, out_last_occupied: I32, out_occupied: I32,
    out_closing: F32, out_midpoint: V3, out_normal: V3,
    w0: I32, w1: I32, w2: I32, w3: I32,
    w4: I32, w5: I32, w6: I32, w7: I32,
    out_substep_impulse: F32, out_first_impulse: F32,
):
    if out_last_occupied[i] == substep_index:
        return
    out_last_occupied[i] = substep_index
    out_occupied[i] = out_occupied[i] + 1
    word, bit = substep_index // 32, substep_index % 32
    _set_mask_word(i, word, bit, w0, w1, w2, w3, w4, w5, w6, w7)
    if out_first_occupied[i] >= 0:
        return
    out_first_occupied[i] = substep_index
    closing, midpoint, normal = _first_contact_values(
        row, count, shapes_a, shapes_b, points_a, points_b, normals,
        forces, shape_body, shape_world, body_q, body_qd)
    out_closing[i] = closing
    out_midpoint[i] = midpoint
    out_normal[i] = normal
    out_first_impulse[i] = out_substep_impulse[i]
@wp.func
def _finish_absent(
    i: int, substep_index: int,
    out_last_occupied: I32,
    out_longest_absent: I32,
):
    last = out_last_occupied[i]
    if last < 0:
        return
    if last >= substep_index:
        return
    absent = substep_index - last - 1
    out_longest_absent[i] = max(out_longest_absent[i], absent)
@wp.kernel(enable_backward=False)
def finish_pair_capture(
    contact_max: int, current_substep: I32, count: I32,
    shapes_a: I32, shapes_b: I32, points_a: V3, points_b: V3,
    normals: V3, forces: Spatial, shape_body: I32, shape_world: I32,
    body_q: Xform, body_qd: Spatial, first_row: I32,
    dt: float, mask_words: int, substep_impulse: F32,
    out_first_occupied: I32, out_last_occupied: I32, out_occupied: I32,
    out_longest_absent: I32, out_closing: F32,
    out_midpoint: V3, out_normal: V3,
    w0: I32, w1: I32, w2: I32, w3: I32,
    w4: I32, w5: I32, w6: I32, w7: I32, out_first_impulse: F32,
):
    i = wp.tid()
    substep_index = current_substep[0]
    row = first_row[i]
    if row >= 0 and row < contact_max:
        _finish_occupied(
            i, row, substep_index, dt, mask_words, count,
            shapes_a, shapes_b, points_a, points_b, normals, forces,
            shape_body, shape_world, body_q, body_qd,
            out_first_occupied, out_last_occupied, out_occupied,
            out_closing, out_midpoint, out_normal,
            w0, w1, w2, w3, w4, w5, w6, w7,
            substep_impulse, out_first_impulse)
        return
    _finish_absent(i, substep_index, out_last_occupied, out_longest_absent)
@wp.kernel(enable_backward=False)
def pack_pair_summary(
    substep_count: I32, capture_sequence: I32, duration_s: F32,
    overflowed: I32, dropped_rows: I32, world: I32,
    shape0: I32, shape1: I32, first_occupied: I32, last_occupied: I32,
    occupied: I32, longest_absent: I32, normal_impulse: F32,
    tangent_impulse: V3, work: F32, slip: F32,
    closing: F32, midpoint: V3, normal: V3,
    w0: I32, w1: I32, w2: I32, w3: I32,
    w4: I32, w5: I32, w6: I32, w7: I32, first_impulse: F32,
    out_substep_count: I32, out_capture_sequence: I32, out_duration_s: F32,
    out_overflowed: I32, out_dropped_rows: I32, out_world: I32,
    out_shape0: I32, out_shape1: I32,
    out_first_occupied: I32, out_last_occupied: I32,
    out_occupied: I32, out_longest_absent: I32, out_normal_impulse: F32,
    out_tangent_impulse: V3, out_work: F32, out_slip: F32,
    out_closing: F32, out_midpoint: V3, out_normal: V3,
    ow0: I32, ow1: I32, ow2: I32, ow3: I32,
    ow4: I32, ow5: I32, ow6: I32, ow7: I32, out_first_impulse: F32,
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
    ow0[i] = w0[i]
    ow1[i] = w1[i]
    ow2[i] = w2[i]
    ow3[i] = w3[i]
    ow4[i] = w4[i]
    ow5[i] = w5[i]
    ow6[i] = w6[i]
    ow7[i] = w7[i]
    out_first_impulse[i] = first_impulse[i]
