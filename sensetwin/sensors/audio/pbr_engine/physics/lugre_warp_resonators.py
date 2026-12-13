"""SDT resonator energy and state-update operations for the LuGre kernel."""
from __future__ import annotations

import warp as wp


@wp.func
def clip(value: wp.float64, low: wp.float64,
         high: wp.float64) -> wp.float64:
    return wp.min(high, wp.max(low, value))


@wp.func
def isnormal_value(value: wp.float64) -> bool:
    return (wp.isfinite(value) and value != wp.float64(0.0)
            and wp.abs(value) >= wp.float64(2.2250738585072014e-308))


@wp.func
def position(coefficients: wp.array(dtype=wp.float64, ndim=2),
             state: wp.array(dtype=wp.float64, ndim=2), row: wp.int32,
             mode: wp.int32, force: wp.float64) -> wp.float64:
    value = (coefficients[mode, 2] * force
             - coefficients[mode, 3] * state[row, 0]
             - coefficients[mode, 4] * state[row, 1])
    return clip(value, -wp.float64(10000.0), wp.float64(10000.0))


@wp.func
def velocity(coefficients: wp.array(dtype=wp.float64, ndim=2),
             state: wp.array(dtype=wp.float64, ndim=2), row: wp.int32,
             mode: wp.int32, value: wp.float64) -> wp.float64:
    return (coefficients[mode, 5] * value
            + coefficients[mode, 6] * state[row, 0])


@wp.func
def body_energy(state: wp.array(dtype=wp.float64, ndim=2),
                coefficients: wp.array(dtype=wp.float64, ndim=2),
                force: wp.float64) -> wp.float64:
    energy = wp.float64(0.0)
    total_gain = wp.float64(0.0)
    for mode in range(coefficients.shape[0] - 1):
        total_gain += coefficients[mode + 1, 7]
    for mode in range(coefficients.shape[0] - 1):
        row = mode + 1
        distributed = force * coefficients[row, 7] / total_gain
        value = position(coefficients, state, row, row, state[row, 3]
                         + distributed)
        speed = velocity(coefficients, state, row, row, value)
        energy += (wp.float64(0.5) * (coefficients[row, 1] * value * value
                   + coefficients[row, 0] * speed * speed)
                   * coefficients[row, 7])
    return energy


@wp.func
def dsp_body(state: wp.array(dtype=wp.float64, ndim=2),
             coefficients: wp.array(dtype=wp.float64, ndim=2)):
    for mode in range(coefficients.shape[0] - 1):
        row = mode + 1
        value = position(coefficients, state, row, row, state[row, 3])
        state[row, 2] = velocity(coefficients, state, row, row, value)
        state[row, 1] = state[row, 0]
        state[row, 0] = value
        state[row, 3] = wp.float64(0.0)
