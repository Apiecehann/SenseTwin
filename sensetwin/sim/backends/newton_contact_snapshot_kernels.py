"""Device kernels for the latest solved rigid-contact snapshot."""
from __future__ import annotations

import warp as wp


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


@wp.func
def _active_contact(i: int, count: int, a: int, b: int):
    if i >= count:
        return False
    if a < 0:
        return False
    return b >= 0


@wp.kernel(enable_backward=False)
def advance_capture_sequence(
    capture_sequence: wp.array(dtype=wp.int32),
):
    """Advance once per capture, including captures with no contacts."""
    wp.atomic_add(capture_sequence, 0, 1)


@wp.kernel(enable_backward=False)
def capture_latest_contacts(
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
    out_count: wp.array(dtype=wp.int32),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
    out_body0: wp.array(dtype=wp.int32),
    out_body1: wp.array(dtype=wp.int32),
    out_point0: wp.array(dtype=wp.vec3),
    out_point1: wp.array(dtype=wp.vec3),
    out_midpoint: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
    out_force: wp.array(dtype=wp.vec3),
    out_torque: wp.array(dtype=wp.vec3),
):
    """Overwrite the latest view using raw local points and pre-step poses."""
    i = wp.tid()
    if i == 0:
        out_count[0] = count[0]
    a = shapes_a[i]
    b = shapes_b[i]
    if not _active_contact(i, count[0], a, b):
        out_shape0[i] = -1
        return
    body0 = shape_body[a]
    body1 = shape_body[b]
    transform0 = _body_transform(body0, body_q)
    transform1 = _body_transform(body1, body_q)
    point0 = wp.transform_point(transform0, points_a[i])
    point1 = wp.transform_point(transform1, points_b[i])
    out_world[i] = _contact_world(shape_world, a, b)
    out_shape0[i] = a
    out_shape1[i] = b
    out_body0[i] = body0
    out_body1[i] = body1
    out_point0[i] = point0
    out_point1[i] = point1
    out_midpoint[i] = 0.5 * (point0 + point1)
    out_normal[i] = normals[i]
    out_force[i] = wp.spatial_top(forces[i])
    out_torque[i] = wp.spatial_bottom(forces[i])
