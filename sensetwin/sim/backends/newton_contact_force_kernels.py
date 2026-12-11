"""Warp kernel that records solved Newton contacts without aggregating them."""
from __future__ import annotations

import warp as wp

from newton._src.sim.contacts import contact_surface_point


@wp.func
def _body_transform(body: int, body_q: wp.array(dtype=wp.transform)):
    if body < 0:
        return wp.transform_identity()
    return body_q[body]


@wp.func
def _contact_world(shape_world: wp.array(dtype=wp.int32), a: int, b: int):
    world = shape_world[a]
    if world < 0:
        world = shape_world[b]
    return world


@wp.kernel(enable_backward=False)
def record_contacts(
    count: wp.array(dtype=wp.int32),
    shapes_a: wp.array(dtype=wp.int32),
    shapes_b: wp.array(dtype=wp.int32),
    points_a: wp.array(dtype=wp.vec3),
    points_b: wp.array(dtype=wp.vec3),
    offsets_a: wp.array(dtype=wp.vec3),
    offsets_b: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    cursor: wp.array(dtype=wp.int32),
    capacity: int,
    time_s: float,
    dt: float,
    step_index: int,
    out_sequence: wp.array(dtype=wp.int32),
    out_time: wp.array(dtype=float),
    out_dt: wp.array(dtype=float),
    out_step: wp.array(dtype=wp.int32),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
    out_body0: wp.array(dtype=wp.int32),
    out_body1: wp.array(dtype=wp.int32),
    out_point0: wp.array(dtype=wp.vec3),
    out_point1: wp.array(dtype=wp.vec3),
    out_midpoint: wp.array(dtype=wp.vec3),
    out_com0: wp.array(dtype=wp.vec3),
    out_com1: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
    out_force: wp.array(dtype=wp.vec3),
    out_torque: wp.array(dtype=wp.vec3),
    out_impulse: wp.array(dtype=wp.vec3),
    out_torque_impulse: wp.array(dtype=wp.vec3),
):
    """Write one ring-buffer slot per active contact and solver substep."""
    i = wp.tid()
    if i >= count[0]:
        return
    a = shapes_a[i]
    b = shapes_b[i]
    if a < 0 or b < 0:
        return
    sequence = wp.atomic_add(cursor, 0, 1)
    slot = sequence % capacity
    out_sequence[slot] = sequence
    body0 = shape_body[a]
    body1 = shape_body[b]
    transform0 = _body_transform(body0, body_q)
    transform1 = _body_transform(body1, body_q)
    point0 = contact_surface_point(
        transform0, points_a[i], offsets_a[i])
    point1 = contact_surface_point(
        transform1, points_b[i], offsets_b[i])
    force = wp.spatial_top(forces[i])
    torque = wp.spatial_bottom(forces[i])
    world = _contact_world(shape_world, a, b)
    out_time[slot] = time_s
    out_dt[slot] = dt
    out_step[slot] = step_index
    out_world[slot] = world
    out_shape0[slot] = a
    out_shape1[slot] = b
    out_body0[slot] = body0
    out_body1[slot] = body1
    out_point0[slot] = point0
    out_point1[slot] = point1
    out_midpoint[slot] = 0.5 * (point0 + point1)
    out_com0[slot] = wp.transform_get_translation(transform0)
    out_com1[slot] = wp.transform_get_translation(transform1)
    out_normal[slot] = normals[i]
    out_force[slot] = force
    out_torque[slot] = torque
    out_impulse[slot] = force * dt
    out_torque_impulse[slot] = torque * dt
