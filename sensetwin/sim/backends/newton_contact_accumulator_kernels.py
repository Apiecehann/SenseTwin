"""Fixed-table Warp kernels for device-side acoustic pair accumulation."""
from __future__ import annotations

import warp as wp

from .newton_contact_accumulator_staging import _find_or_insert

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
)
PAIR_FIELDS = tuple(name for name, _dtype, _fill in PAIR_SPECS)
DRAIN_SPECS = (
    ("substep_count", wp.int32, 1), ("capture_sequence", wp.int32, 1),
    ("duration_s", wp.float32, 1), ("overflowed", wp.int32, 1),
    ("dropped_contact_rows", wp.int32, 1),
)


@wp.func
def _body_transform(body: int, body_q: wp.array(dtype=wp.transform)):
    if body < 0:
        return wp.transform_identity()
    return body_q[body]


@wp.func
def _endpoint(shape: int, point: wp.vec3,
              shape_body: wp.array(dtype=wp.int32),
              body_q: wp.array(dtype=wp.transform)):
    body = shape_body[shape]
    transform = _body_transform(body, body_q)
    return wp.transform_point(transform, point)


@wp.func
def _contact_world(shape_world: wp.array(dtype=wp.int32), a: int, b: int):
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
    i: int,
    count: int,
    shapes_a: wp.array(dtype=wp.int32),
    shapes_b: wp.array(dtype=wp.int32),
    points_a: wp.array(dtype=wp.vec3),
    points_b: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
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
                    body_q: wp.array(dtype=wp.transform),
                    body_qd: wp.array(dtype=wp.spatial_vector)):
    if body < 0:
        return wp.vec3()
    velocity = body_qd[body]
    center = wp.transform_get_translation(body_q[body])
    angular = wp.spatial_bottom(velocity)
    return wp.spatial_top(velocity) + wp.cross(angular, point - center)


@wp.func
def _relative_velocity(
    shape0: int, shape1: int, point0: wp.vec3, point1: wp.vec3,
    shape_body: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
):
    body0 = shape_body[shape0]
    body1 = shape_body[shape1]
    velocity0 = _point_velocity(body0, point0, body_q, body_qd)
    velocity1 = _point_velocity(body1, point1, body_q, body_qd)
    return velocity0 - velocity1


@wp.kernel(enable_backward=False)
def begin_pair_capture(
    contact_max: int, dt: float, substep_index: int,
    first_row: wp.array(dtype=wp.int32),
    substep_count: wp.array(dtype=wp.int32),
    capture_sequence: wp.array(dtype=wp.int32),
    duration_s: wp.array(dtype=wp.float32),
    current_substep: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    first_row[i] = contact_max
    if i == 0:
        current_substep[0] = max(substep_index, substep_count[0])
        added = current_substep[0] + 1 - substep_count[0]
        duration_s[0] += float(added) * dt
        capture_sequence[0] += added
        substep_count[0] = current_substep[0] + 1


@wp.kernel(enable_backward=False)
def accumulate_pair_rows(
    count: wp.array(dtype=wp.int32),
    shapes_a: wp.array(dtype=wp.int32),
    shapes_b: wp.array(dtype=wp.int32),
    points_a: wp.array(dtype=wp.vec3),
    points_b: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    capacity: int,
    dt: float,
    states: wp.array(dtype=wp.int32),
    first_row: wp.array(dtype=wp.int32),
    overflowed: wp.array(dtype=wp.int32),
    dropped_rows: wp.array(dtype=wp.int32),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
    out_normal_impulse: wp.array(dtype=wp.float32),
    out_tangent_impulse: wp.array(dtype=wp.vec3),
    out_work: wp.array(dtype=wp.float32),
    out_slip: wp.array(dtype=wp.float32),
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
    wp.atomic_add(out_tangent_impulse, slot, tangent_force * dt)
    wp.atomic_add(out_work, slot, work)
    wp.atomic_add(out_slip, slot, slip)


@wp.func
def _first_contact_values(
    row: int,
    count: wp.array(dtype=wp.int32),
    shapes_a: wp.array(dtype=wp.int32),
    shapes_b: wp.array(dtype=wp.int32),
    points_a: wp.array(dtype=wp.vec3),
    points_b: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
):
    _world, a, b, p0, p1, normal, _force = _canonical_row(
        row, count[0], shapes_a, shapes_b, points_a, points_b, normals,
        forces, shape_body, shape_world, body_q)
    relative = _relative_velocity(
        a, b, p0, p1, shape_body, body_q, body_qd)
    closing = max(0.0, -wp.dot(relative, normal))
    return closing, 0.5 * (p0 + p1), normal


@wp.func
def _finish_occupied(
    i: int, row: int, substep_index: int,
    count: wp.array(dtype=wp.int32),
    shapes_a: wp.array(dtype=wp.int32),
    shapes_b: wp.array(dtype=wp.int32),
    points_a: wp.array(dtype=wp.vec3),
    points_b: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    out_first_occupied: wp.array(dtype=wp.int32),
    out_last_occupied: wp.array(dtype=wp.int32),
    out_occupied: wp.array(dtype=wp.int32),
    out_closing: wp.array(dtype=wp.float32),
    out_midpoint: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
):
    if out_last_occupied[i] == substep_index:
        return
    out_last_occupied[i] = substep_index
    out_occupied[i] = out_occupied[i] + 1
    if out_first_occupied[i] >= 0:
        return
    out_first_occupied[i] = substep_index
    closing, midpoint, normal = _first_contact_values(
        row, count, shapes_a, shapes_b, points_a, points_b, normals,
        forces, shape_body, shape_world, body_q, body_qd)
    out_closing[i] = closing
    out_midpoint[i] = midpoint
    out_normal[i] = normal


@wp.func
def _finish_absent(
    i: int, substep_index: int,
    out_last_occupied: wp.array(dtype=wp.int32),
    out_longest_absent: wp.array(dtype=wp.int32),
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
    contact_max: int,
    current_substep: wp.array(dtype=wp.int32),
    count: wp.array(dtype=wp.int32),
    shapes_a: wp.array(dtype=wp.int32),
    shapes_b: wp.array(dtype=wp.int32),
    points_a: wp.array(dtype=wp.vec3),
    points_b: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    first_row: wp.array(dtype=wp.int32),
    out_first_occupied: wp.array(dtype=wp.int32),
    out_last_occupied: wp.array(dtype=wp.int32),
    out_occupied: wp.array(dtype=wp.int32),
    out_longest_absent: wp.array(dtype=wp.int32),
    out_closing: wp.array(dtype=wp.float32),
    out_midpoint: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    substep_index = current_substep[0]
    row = first_row[i]
    if row >= 0 and row < contact_max:
        _finish_occupied(
            i, row, substep_index, count, shapes_a, shapes_b, points_a,
            points_b, normals, forces, shape_body, shape_world, body_q,
            body_qd, out_first_occupied, out_last_occupied, out_occupied,
            out_closing, out_midpoint, out_normal)
        return
    _finish_absent(i, substep_index, out_last_occupied, out_longest_absent)
