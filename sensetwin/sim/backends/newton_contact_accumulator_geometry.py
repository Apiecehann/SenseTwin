"""Warp helpers for canonical contact geometry and pre-step motion."""
from __future__ import annotations

import warp as wp

from .newton_contact_accumulator_schema import I32, Spatial, V3, Xform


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
def _contact_normal_is_valid(normal: wp.vec3):
    finite = (wp.isfinite(normal[0]) and wp.isfinite(normal[1])
              and wp.isfinite(normal[2]))
    scale = max(max(abs(normal[0]), abs(normal[1])), abs(normal[2]))
    return finite and scale > 0.0


@wp.func
def _unit_contact_normal(normal: wp.vec3):
    scale = max(max(abs(normal[0]), abs(normal[1])), abs(normal[2]))
    scaled = normal / scale
    return scaled / wp.length(scaled)


@wp.func
def _record_invalid_normal(
    row: int, count: int, normal: wp.vec3, shapes_a: I32, shapes_b: I32,
    shape_world: I32, invalid_count: I32, first_row: I32, first_world: I32,
    first_shape0: I32, first_shape1: I32, first_normal: V3,
):
    if _row_is_valid(row, count, shapes_a[row], shapes_b[row]) == 0:
        return
    if wp.atomic_add(invalid_count, 0, 1) == 0:
        first_row[0] = row
        first_world[0] = _contact_world(shape_world, shapes_a[row],
                                       shapes_b[row])
        first_shape0[0] = min(shapes_a[row], shapes_b[row])
        first_shape1[0] = max(shapes_a[row], shapes_b[row])
        first_normal[0] = normal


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
    if not _contact_normal_is_valid(normal):
        return -1, -1, -1, wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
    return _ordered_row(
        world, a, b, points_a[i], points_b[i], _unit_contact_normal(normal),
        wp.spatial_top(forces[i]), shape_body, body_q)


@wp.func
def _ordered_row(world: int, a: int, b: int, pa: wp.vec3, pb: wp.vec3,
                 normal: wp.vec3, force: wp.vec3, shape_body: I32,
                 body_q: Xform):
    point0 = _endpoint(a, pa, shape_body, body_q)
    point1 = _endpoint(b, pb, shape_body, body_q)
    if a <= b:
        return world, a, b, point0, point1, normal, force
    return world, b, a, point1, point0, -normal, -force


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


@wp.func
def _relative_angular_velocity(
    shape0: int, shape1: int, shape_body: I32, body_qd: Spatial,
):
    body0 = shape_body[shape0]
    body1 = shape_body[shape1]
    return _body_angular(body0, body_qd) - _body_angular(body1, body_qd)


@wp.func
def _body_angular(body: int, body_qd: Spatial):
    if body < 0:
        return wp.vec3()
    return wp.spatial_bottom(body_qd[body])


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
