"""SDT energy-conserving interactor force solve for the LuGre kernel."""
from __future__ import annotations

import warp as wp

from .lugre_warp_resonators import (
    body_energy, isnormal_value, position, velocity,
)


@wp.struct
class ForceResult:
    force: wp.float64
    energy: wp.float64


@wp.func
def _guide_energy(state: wp.array(dtype=wp.float64, ndim=2),
                  coefficients: wp.array(dtype=wp.float64, ndim=2),
                  force: wp.float64) -> wp.float64:
    value = position(coefficients, state, 0, 0, force)
    speed = velocity(coefficients, state, 0, 0, value)
    return wp.float64(0.5) * speed * speed


@wp.func
def _needs_bisection(w: wp.float64, h: wp.float64,
                     count: wp.int32) -> bool:
    return (w > wp.float64(0.0) or w < -wp.float64(0.001) * h) and count < 50


@wp.func
def _force_energy(state: wp.array(dtype=wp.float64, ndim=2),
                  coefficients: wp.array(dtype=wp.float64, ndim=2),
                  force: wp.float64) -> wp.float64:
    if not isnormal_value(force):
        force = wp.float64(0.0)
    return (_guide_energy(state, coefficients, force)
            + body_energy(state, coefficients, -force))


@wp.func
def _next_bracket(w: wp.float64, lower: wp.float64, upper: wp.float64,
                  force: wp.float64) -> wp.vec2d:
    if w < wp.float64(0.0):
        return wp.vec2d(force, upper)
    return wp.vec2d(lower, force)


@wp.func
def _bisect(force: wp.float64, w: wp.float64, h: wp.float64,
            state: wp.array(dtype=wp.float64, ndim=2),
            coefficients: wp.array(dtype=wp.float64, ndim=2)) -> ForceResult:
    result = ForceResult()
    lower = wp.float64(0.0)
    upper = force
    count = wp.int32(0)
    while _needs_bisection(w, h, count):
        force = (lower + upper) / wp.float64(2.0)
        w = _force_energy(state, coefficients, force) - h
        bracket = _next_bracket(w, lower, upper, force)
        lower = bracket[0]
        upper = bracket[1]
        count += 1
    result.force = force
    result.energy = -w
    return result


@wp.func
def initial_energy(state: wp.array(dtype=wp.float64, ndim=2),
                   coefficients: wp.array(dtype=wp.float64, ndim=2)
                   ) -> wp.float64:
    return (_guide_energy(state, coefficients, wp.float64(0.0))
            + body_energy(state, coefficients, wp.float64(0.0)))


@wp.func
def solve_force(raw: wp.float64, h: wp.float64,
                state: wp.array(dtype=wp.float64, ndim=2),
                coefficients: wp.array(dtype=wp.float64, ndim=2),
                dt: wp.float64) -> ForceResult:
    force = raw
    w = _force_energy(state, coefficients, force) - h
    if w > wp.float64(0.0):
        return _bisect(force, w, h, state, coefficients)
    result = ForceResult()
    result.force = force
    result.energy = -w
    return result
