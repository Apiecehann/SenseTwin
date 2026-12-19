"""Resolve conjugate contact motion and solved work on shape zero."""
from __future__ import annotations

import warp as wp

from .newton_contact_accumulator_geometry import _relative_angular_velocity
from .newton_contact_accumulator_schema import I32, Spatial, V3, Xform


@wp.func
def _velocity(body: int, point: wp.vec3, poses: Xform, twists: Spatial,
              com: V3):
    if body < 0:
        return wp.vec3()
    center = wp.transform_get_translation(poses[body])
    if com:
        center = wp.transform_point(poses[body], com[body])
    twist = twists[body]
    return wp.spatial_top(twist) + wp.cross(
        wp.spatial_bottom(twist), point - center)


@wp.func
def _tangent(vector: wp.vec3, normal: wp.vec3):
    return vector - wp.dot(vector, normal) * normal


@wp.func
def resistance(force: wp.vec3, torque: wp.vec3, normal: wp.vec3,
                velocity: wp.vec3, angular: wp.vec3, dt: float):
    tangent = _tangent(force, normal)
    slip = _tangent(velocity, normal)
    roll = _tangent(angular, normal)
    spin = wp.dot(angular, normal)
    # MJWarp returns a free couple at contact.pos. The moment of the
    # tangential force is already accounted for by contact-point slip.
    power = wp.vec3(
        max(0.0, -wp.dot(tangent, slip)),
        max(0.0, -wp.dot(_tangent(torque, normal), roll)),
        max(0.0, -wp.dot(torque, normal) * spin))
    impulse = max(0.0, -wp.dot(force, normal)) * dt
    speeds = wp.vec3(wp.length(slip), wp.length(roll), abs(spin))
    return impulse, tangent * dt, power * dt, speeds * impulse


@wp.func
def motion(a: int, b: int, point: wp.vec3, bodies: I32, poses: Xform,
           twists: Spatial, com: V3):
    velocity = _velocity(bodies[a], point, poses, twists, com)
    velocity -= _velocity(bodies[b], point, poses, twists, com)
    return velocity, _relative_angular_velocity(a, b, bodies, twists)


@wp.func
def point_evidence(a: int, b: int, point: wp.vec3, wrench: wp.spatial_vector,
                   original_a: int, bodies: I32, poses: Xform,
                   twists: Spatial, com: V3):
    velocity, angular = motion(a, b, point, bodies, poses, twists, com)
    torque = wp.spatial_bottom(wrench)
    if a != original_a:
        torque = -torque
    return torque, velocity, angular


@wp.func
def mean_speeds(weighted: wp.vec3, impulse: float):
    if impulse > 0.0:
        return weighted / impulse
    return wp.vec3()
